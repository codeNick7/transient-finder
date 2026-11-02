"""Re-validation of published objects (plan revalidation_2026-11-01, R3): does the pipeline,
run on the public ZTF frames, independently find the object, and how strongly?

Every check is a named rule with a recorded measurement; a check that cannot apply (e.g. a
cross-night link for an object seen on one night) is 'n/a' and leaves the score - the score is
the percentage of APPLICABLE checks passed, with no hidden weights.

Tiers (deterministic, from the checks):
- not_observable : no processed frame contains the published position at the published time
                   (no frames, all failed ZTF quality, or still to be processed);
- not_recovered  : observable, but no detection at the published position;
- weak           : recovered, but fewer than the 'likely' conditions;
- likely         : recovered AND position agrees AND score >= LIKELY_SCORE;
- confirmed      : likely AND the pipeline's own evidence of a real object (NEO: an intra-night
                   tracklet; SN: detected at a fixed position on >= 2 nights or proven stationary
                   within a night) AND score >= CONFIRMED_SCORE.
The published record is used only to say WHERE to look; nothing about the pipeline's own
decisions (filters, braai, linking, digest2) is changed by it.
"""
import json
import sqlite3
import statistics
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time

from transient_finder import sky
from transient_finder.evaluation import truth

NEO_MATCH_ARCSEC = truth.MPC_MATCH_ARCSEC    # 3" (ZTF's own known-object radius)
SN_MATCH_ARCSEC = 2.0
ASTROMETRY_MAX_ARCSEC = 1.0                 # median offset; ZTF astrometry is ~0.1-0.3"
DIGEST2_NEO_MIN = 65.0                      # MPC NEOCP posting threshold
BRAAI_REAL_MIN = 0.5
TRAIL_RATE_MAX_FRAC = 0.25                  # as the A7 trail/SkyBoT motion agreement
NEO_MAG_MAX_DIFF = 0.5                      # our diff-image mag vs the MPC-reported I41 mag
SN_PEAK_MAG_TOL = 0.75                      # our brightest diff mag vs the BTS peak (nights within +-15 d)
OWN_TRACKLET_MIN_MEMBERS = 2
LIKELY_SCORE = 50.0
CONFIRMED_SCORE = 75.0


def _check(name: str, passed, value, rule: str) -> dict:
    """passed: True / False / None (= n/a)."""
    return {"check": name, "passed": passed, "value": value, "rule": rule}


def score_and_tier(checks: list[dict], observable: bool, recovered: bool, position_ok: bool, real_evidence: bool) -> tuple[float | None, str]:
    applicable = [c for c in checks if c["passed"] is not None]
    score = round(100.0 * sum(bool(c["passed"]) for c in applicable) / len(applicable), 1) if applicable else None
    if not observable:
        return None, "not_observable"
    if not recovered:
        return score, "not_recovered"
    if position_ok and score >= LIKELY_SCORE:
        if real_evidence and score >= CONFIRMED_SCORE:
            return score, "confirmed"
        return score, "likely"
    return score, "weak"


def _cands(conn, ids):
    if not ids:
        return []
    q = ",".join("?" * len(ids))
    return conn.execute(f"SELECT * FROM candidates WHERE id IN ({q})", list(ids)).fetchall()


def _tracklets_of(conn, cand_ids, kind):
    """Tracklets that are the OBJECT'S OWN: at least 2 of its members, and at least half of them,
    are the object's detections. (Measured 2026-11-02: a tracklet holding ONE real detection plus
    two unrelated ones is a chance alignment, not the pipeline finding the object's motion.)"""
    if not cand_ids:
        return []
    q = ",".join("?" * len(cand_ids))
    rows = conn.execute(f"SELECT DISTINCT t.*, s.neo_score FROM tracklets t JOIN tracklet_members m ON m.tracklet_id = t.id "
                        f"LEFT JOIN tracklet_scores s ON s.tracklet_id = t.id WHERE m.candidate_id IN ({q}) AND t.kind = ?",
                        [*cand_ids, kind]).fetchall()
    own = set(cand_ids)
    out = []
    for t in rows:
        members = {r[0] for r in conn.execute("SELECT candidate_id FROM tracklet_members WHERE tracklet_id = ?", (t["id"],))}
        hits = len(members & own)
        if hits >= OWN_TRACKLET_MIN_MEMBERS and hits >= len(members) / 2:
            out.append(t)
    return out


def _arcs_of(conn, tracklet_ids):
    if not tracklet_ids:
        return []
    q = ",".join("?" * len(tracklet_ids))
    return conn.execute(f"SELECT DISTINCT a.*, s.neo_score FROM tracklet_links l JOIN tracklets a ON a.id = l.arc_id "
                        f"LEFT JOIN tracklet_scores s ON s.tracklet_id = a.id WHERE l.tracklet_id IN ({q})", list(tracklet_ids)).fetchall()


def _frame_status(conn, campaign_id) -> dict:
    return dict(conn.execute("SELECT status, COUNT(*) FROM jobs WHERE campaign_id = ? GROUP BY status", (campaign_id,)).fetchall())


def _night(o: dict) -> str:
    return Time(o["mjd"], format="mjd").iso[:10]


def _trail_of(conn, cand_id):
    return conn.execute("SELECT t.* FROM trails t JOIN trail_members tm ON tm.trail_id = t.id WHERE tm.candidate_id = ?",
                        (cand_id,)).fetchone()


def assess_neo(conn: sqlite3.Connection, campaign_id: int, truth_path: Path, jpl: dict | None = None) -> dict:
    """A trailed (fast) NEO is one elongated detection per exposure: its position is the trail
    centroid and its motion evidence is the measured trail (H5), whose rate is compared with the
    MPC rate; a point-like NEO's motion evidence is a within-night tracklet.
    jpl: optional {job_id: {"ra_deg", "dec_deg", ...}} - the JPL Horizons position at each frame's
    mid-exposure, a second astrometric reference (single published observations can be off:
    2024 YR4's published trail ends are 1.17" from the JPL orbit, ours 0.19")."""
    name, matches = truth.mpc_observation_matches(conn, truth_path, campaign_id, NEO_MATCH_ARCSEC)
    on_frames = [m for m in matches if m["job_id"] is not None]
    hit = [m for m in on_frames if m["candidate_id"] is not None]
    cand_ids = sorted({m["candidate_id"] for m in hit})
    cands = {c["id"]: c for c in _cands(conn, cand_ids)}
    nights_obs = sorted({_night(m["obs"]) for m in on_frames})
    nights_hit = sorted({_night(m["obs"]) for m in hit})
    trails = {i: t for i in cand_ids if (t := _trail_of(conn, i)) is not None}
    offsets, offsets_jpl = [], []
    for m in hit:
        t = trails.get(m["candidate_id"])
        ours = t if t is not None else cands[m["candidate_id"]]
        here = SkyCoord(ours["ra"], ours["dec"], unit="deg")
        if t is not None:
            m["sep_arcsec"] = float(SkyCoord(m["pred_ra"], m["pred_dec"], unit="deg").separation(here).arcsec)
        offsets.append(m["sep_arcsec"])
        if jpl and m["job_id"] in jpl:
            ref = jpl[m["job_id"]]
            m["sep_jpl_arcsec"] = float(SkyCoord(ref["ra_deg"], ref["dec_deg"], unit="deg").separation(here).arcsec)
            offsets_jpl.append(m["sep_jpl_arcsec"])
    med_jpl = round(statistics.median(offsets_jpl), 3) if offsets_jpl else None
    rate_err_by_cand = {m["candidate_id"]: abs(trails[m["candidate_id"]]["rate_arcsec_h"] / m["rate_arcsec_h"] - 1) for m in hit
                        if m["candidate_id"] in trails and m.get("rate_arcsec_h") and trails[m["candidate_id"]]["rate_arcsec_h"]}
    rate_err = list(rate_err_by_cand.values())
    # a trail is evidence of THIS object's motion unless its measured rate disagrees with the
    # published one (no published rate - a single observation that night - leaves it credited)
    trails_agreeing = {i: t for i, t in trails.items() if rate_err_by_cand.get(i, 0.0) <= TRAIL_RATE_MAX_FRAC}
    med_off = round(statistics.median(offsets), 3) if offsets else None
    passed_h1 = [i for i in cand_ids if (cands[i]["rejection_reason"] or "") == ""]
    tr = _tracklets_of(conn, cand_ids, "intra_night")
    arcs = _arcs_of(conn, [t["id"] for t in tr])
    d2 = [x["neo_score"] for x in [*tr, *arcs] if x["neo_score"] is not None]
    rb = [cands[i]["rb_score"] for i in cand_ids if cands[i]["rb_score"] is not None]
    mag_d = [abs(cands[m["candidate_id"]]["mag_auto"] - m["obs"]["mag"]) for m in hit
             if m["obs"].get("mag") is not None and cands[m["candidate_id"]]["mag_auto"] is not None]
    statuses = sorted({cands[i]["match_status"] or "none" for i in cand_ids})
    moving = bool(tr) or bool(trails_agreeing)
    frac = len(hit) / len(on_frames) if on_frames else None
    checks = [
        _check("recovered", (frac >= 0.5) if frac is not None else None, f"{len(hit)}/{len(on_frames)} MPC exposures",
               f"detection within {NEO_MATCH_ARCSEC}\" in >= 50% of the MPC I41 exposures we processed"),
        _check("astrometry", (med_off <= ASTROMETRY_MAX_ARCSEC or (med_jpl is not None and med_jpl <= ASTROMETRY_MAX_ARCSEC))
               if med_off is not None else (False if on_frames else None), {"mpc": med_off, "jpl": med_jpl},
               f"median offset <= {ASTROMETRY_MAX_ARCSEC}\" to the published MPC positions or to the JPL orbit (Horizons)"),
        _check("photometry", (statistics.median(mag_d) <= NEO_MAG_MAX_DIFF) if mag_d else None,
               round(statistics.median(mag_d), 3) if mag_d else None, f"median |our mag - MPC mag| <= {NEO_MAG_MAX_DIFF}"),
        _check("passes_filters", (len(passed_h1) >= len(cand_ids) / 2) if cand_ids else (False if on_frames else None),
               f"{len(passed_h1)}/{len(cand_ids)}", "H1 artefact filters keep >= half of its detections"),
        _check("braai_real", (statistics.median(rb) >= BRAAI_REAL_MIN) if rb else None,
               round(statistics.median(rb), 3) if rb else None, f"median braai score >= {BRAAI_REAL_MIN} (per detection)"),
        _check("motion_detected", moving if on_frames else None, {"tracklets": len(tr), "trails": len(trails_agreeing)},
               "its motion found by the pipeline: a within-night tracklet, or a measured trail whose rate agrees"),
        _check("trail_rate", (max(rate_err) <= TRAIL_RATE_MAX_FRAC) if rate_err else None,
               round(max(rate_err), 4) if rate_err else None, f"trail rate within {TRAIL_RATE_MAX_FRAC:.0%} of the MPC rate"),
        _check("tracklet_braai_tier", any(t["confidence"] == "high" for t in tr) if tr else (None if trails else (False if on_frames else None)),
               sorted({t["confidence"] for t in tr}), "a tracklet in the braai 'high' confidence tier"),
        _check("cross_night_arc", bool(arcs) if len(nights_hit) >= 2 else None, len(arcs), "tracklets of >= 2 nights linked into one arc"),
        _check("digest2_neo", (max(d2) >= DIGEST2_NEO_MIN) if d2 else (None if trails and not tr else (False if on_frames else None)),
               round(max(d2), 1) if d2 else None, f"digest2 NEO score >= {DIGEST2_NEO_MIN} (NEOCP threshold)"),
        _check("catalog_identified", ("known_asteroid" in statuses) if cand_ids else None, statuses,
               "cross-reference matched it to a catalogued asteroid by position AND motion (SkyBoT)"),
    ]
    score, tier = score_and_tier(checks, bool(on_frames), bool(hit), checks[1]["passed"] is True, moving)
    per_frame = [{"job_id": m["job_id"], "night": _night(m["obs"]), "obs_utc": Time(m["obs"]["mjd"], format="mjd").isot[:19],
                  "pred_ra": m.get("pred_ra"), "pred_dec": m.get("pred_dec"), "candidate_id": m["candidate_id"],
                  "sep_arcsec": m["sep_arcsec"], "sep_jpl_arcsec": m.get("sep_jpl_arcsec"), "mpc_mag": m["obs"].get("mag")}
                 for m in on_frames]
    return {"kind": "neo", "target": name, "tier": tier, "score": score, "checks": checks, "per_frame": per_frame,
            "nights_observable": nights_obs, "nights_recovered": nights_hit, "candidate_ids": cand_ids,
            "frames": _frame_status(conn, campaign_id), "mpc_exposures": len(matches), "mpc_exposures_on_frames": len(on_frames)}


def _nearest_candidate(conn, job_id, ra, dec, radius):
    where, params = sky.box_sql(ra % 360.0, dec, radius / 3600.0 * 2)
    rows = conn.execute(f"SELECT * FROM candidates WHERE job_id = ? AND {where}", [job_id, *params]).fetchall()
    if not rows:
        return None, None
    sep = SkyCoord(ra, dec, unit="deg").separation(SkyCoord([r["ra"] for r in rows], [r["dec"] for r in rows], unit="deg")).arcsec
    i = int(np.argmin(sep))
    return (rows[i], float(sep[i])) if sep[i] <= radius else (None, float(sep[i]))


def assess_sn(conn: sqlite3.Connection, campaign_id: int, ra: float, dec: float, name: str, peak_mag: float | None,
              peak_filter: str | None = None) -> dict:
    """peak_filter: the band of the published peak ('g'/'r'/'i'); the photometry check compares only
    our detections in that band (a g/r/i mix against an r-band peak is not like for like:
    measured 2026-11-02, mixing bands made our brightest systematically 0.0-0.9 mag too bright)."""
    jobs = conn.execute("SELECT * FROM jobs WHERE campaign_id = ? AND status = 'detected' ORDER BY epoch_mid_mjd", (campaign_id,)).fetchall()
    hits, per_frame = [], []
    for j in jobs:
        c, sep = _nearest_candidate(conn, j["id"], ra, dec, SN_MATCH_ARCSEC)
        per_frame.append({"job_id": j["id"], "night": j["night"], "filtercode": j["filtercode"], "candidate_id": c["id"] if c else None,
                          "sep_arcsec": sep, "mag": c["mag_auto"] if c else None, "rb": c["rb_score"] if c else None})
        if c is not None:
            hits.append((j, c, sep))
    cand_ids = [c["id"] for _, c, _ in hits]
    nights_obs = sorted({j["night"] for j in jobs})
    nights_hit = sorted({j["night"] for j, _, _ in hits})
    offsets = [s for _, _, s in hits]
    med_off = round(statistics.median(offsets), 3) if offsets else None
    frac = len(hits) / len(jobs) if jobs else None
    rb = [c["rb_score"] for _, c, _ in hits if c["rb_score"] is not None]
    passed_h1 = [c for _, c, _ in hits if (c["rejection_reason"] or "") == ""]
    stationary = any(c["stationary"] == 1 for _, c, _ in hits)
    star = [c for _, c, _ in hits if c["gaia_source_id"] is not None]
    mover = [c for _, c, _ in hits if c["match_status"] == "known_asteroid"]
    band = f"z{peak_filter}" if peak_filter else None
    mags = [c["mag_auto"] for j, c, _ in hits if c["mag_auto"] is not None and not c["photometry_unreliable"]
            and (band is None or j["filtercode"] == band)]
    brightest = round(min(mags), 3) if mags else None
    persistent = len(nights_hit) >= 2 or stationary
    checks = [
        _check("recovered", (frac >= 0.5) if frac is not None else None, f"{len(hits)}/{len(jobs)} frames",
               f"detection within {SN_MATCH_ARCSEC}\" of the TNS position in >= 50% of processed frames"),
        _check("astrometry", (med_off <= ASTROMETRY_MAX_ARCSEC) if med_off is not None else (False if jobs else None),
               med_off, f"median offset to TNS <= {ASTROMETRY_MAX_ARCSEC}\""),
        _check("photometry_vs_peak", (abs(brightest - peak_mag) <= SN_PEAK_MAG_TOL) if (brightest is not None and peak_mag) else None,
               None if brightest is None or not peak_mag else round(brightest - peak_mag, 3),
               f"our brightest diff mag in the peak's band within {SN_PEAK_MAG_TOL} mag of the BTS peak"),
        _check("passes_filters", (len(passed_h1) >= len(hits) / 2) if hits else (False if jobs else None),
               f"{len(passed_h1)}/{len(hits)}", "H1 artefact filters keep >= half of its detections"),
        _check("braai_real", (statistics.median(rb) >= BRAAI_REAL_MIN) if rb else None,
               round(statistics.median(rb), 3) if rb else None, f"median braai score >= {BRAAI_REAL_MIN}"),
        _check("persistent_fixed_position", persistent if jobs else None, {"nights": len(nights_hit), "stationary_flag": stationary},
               "at the same position on >= 2 nights, or proven stationary within a night"),
        # Known limit: any Gaia DR3 source within the match radius counts, and Gaia also catalogues
        # some compact galaxy nuclei, so a nuclear supernova could fail this check (none of the 20
        # re-validated SNe did; our Gaia cache holds no galaxy-classification column to tell them apart).
        _check("not_a_star", (not star) if hits else None, len(star), "no Gaia source at the position (a variable star would be one)"),
        _check("not_a_moving_object", (not mover) if hits else None, len(mover), "not cross-matched to a known asteroid"),
    ]
    score, tier = score_and_tier(checks, bool(jobs), bool(hits), checks[1]["passed"] is True, persistent)
    return {"kind": "sn", "target": name, "tier": tier, "score": score, "checks": checks,
            "nights_observable": nights_obs, "nights_recovered": nights_hit, "candidate_ids": cand_ids,
            "frames": _frame_status(conn, campaign_id), "per_frame": per_frame, "brightest_mag": brightest}


def flatten(result: dict) -> dict:
    """One CSV row: tier, score and each check's pass/value."""
    row = {k: result.get(k) for k in ("kind", "target", "campaign", "tier", "score")}
    for c in result["checks"]:
        row[c["check"]] = {True: "pass", False: "FAIL", None: "n/a"}[c["passed"]]
        row[c["check"] + "_value"] = json.dumps(c["value"]) if isinstance(c["value"], (list, dict)) else c["value"]
    return row
