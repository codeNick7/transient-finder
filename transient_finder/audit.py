"""Timeline audit (amendment T4): list every record in a campaign that violates the per-source
time rules of amendment section T3. Read-only. A clean campaign returns all-empty lists."""
import sqlite3

from transient_finder import db
from transient_finder.timeline import parse_utc, reference_is_valid

EPOCH_TOLERANCE_DAYS = 1e-6  # ~0.09 s: same-epoch check, robust to float round-trips

RULES = (
    "job_outside_window",            # frame mid-exposure not inside [start, end)
    "job_epoch_missing",             # processed frame with no mid-exposure epoch recorded
    "candidate_epoch_mismatch",      # candidate epoch missing or != its frame's epoch
    "crossref_epoch_mismatch",       # catalog lookups not done at the candidate's epoch
    "tle_match_invalid",             # satellite match from an element set not valid at that epoch
    "template_not_pre_window_reference",  # template is not a reference built before the window
)


def audit_campaign(conn: sqlite3.Connection, campaign_id: int, max_tle_age_days: float) -> dict[str, list[int]]:
    campaign = conn.execute("SELECT * FROM campaigns WHERE id = ?", (campaign_id,)).fetchone()
    if campaign is None:
        raise ValueError(f"no campaign with id {campaign_id}")
    window = db.campaign_window(campaign)
    start_mjd, end_mjd = window.start.mjd, window.end.mjd
    v = {rule: [] for rule in RULES}

    jobs = conn.execute("SELECT * FROM jobs WHERE campaign_id = ?", (campaign_id,)).fetchall()
    job_epoch = {}
    for j in jobs:
        job_epoch[j["id"]] = j["epoch_mid_mjd"]
        if j["epoch_mid_mjd"] is None:
            if j["status"] == "detected":
                v["job_epoch_missing"].append(j["id"])
        elif not (start_mjd <= j["epoch_mid_mjd"] < end_mjd):
            v["job_outside_window"].append(j["id"])

    valid_reference_ids = {
        r["id"] for r in conn.execute("SELECT id, end_obs_utc FROM reference_images")
        if reference_is_valid(parse_utc(r["end_obs_utc"]), window)
    }

    if not job_epoch:
        return v
    placeholders = ",".join("?" * len(job_epoch))
    for c in conn.execute(f"SELECT * FROM candidates WHERE job_id IN ({placeholders})", list(job_epoch)):
        e, je = c["epoch_mid_mjd"], job_epoch[c["job_id"]]
        if e is None or je is None or abs(e - je) > EPOCH_TOLERANCE_DAYS:
            v["candidate_epoch_mismatch"].append(c["id"])
        if c["crossref_checked_at"] is not None and (
                c["crossref_epoch_mjd"] is None or e is None
                or abs(c["crossref_epoch_mjd"] - e) > EPOCH_TOLERANCE_DAYS):
            v["crossref_epoch_mismatch"].append(c["id"])
        if c["tle_match"] is not None and (
                c["tle_epoch_mjd"] is None or e is None
                or abs(c["tle_epoch_mjd"] - e) > max_tle_age_days):
            v["tle_match_invalid"].append(c["id"])
        # the difference image must come from a registered reference built entirely before the
        # window (D7) - leave-one-out templates (no reference id) are in-window by construction
        if c["reference_image_id"] not in valid_reference_ids:
            v["template_not_pre_window_reference"].append(c["id"])
    return v


def jobs_without_campaign(conn: sqlite3.Connection) -> list[int]:
    return [r[0] for r in conn.execute("SELECT id FROM jobs WHERE campaign_id IS NULL")]

