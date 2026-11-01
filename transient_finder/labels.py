"""H3 (user decision D4): automatic labels + a stratified review queue + label agreement.

Automatic labels (candidates.auto_label), kept apart from the user's labels (candidates.label,
'approved' / 'rejected' from the dashboard):
- 'real'      : position-and-motion match to a known solar-system object (match_status
                known_asteroid, A7.2) or the campaign target's MPC astrometry;
- 'bogus'     : rejected by an UNAMBIGUOUS H1 filter - ZTF-flagged bad pixels, an L.A.Cosmic cosmic
                ray, or a dipole sitting on a Gaia star (a subtraction residual);
- 'satellite' : on a satellite/aircraft/meteor streak (real light, not an astrophysical transient:
                never used as 'real' or 'bogus' for training).
Everything else stays unlabelled. A real match always wins over a bogus filter.
"""
import json
import random
import sqlite3
from pathlib import Path

from transient_finder.evaluation import truth

UNAMBIGUOUS_BOGUS = ("bad_pixels", "cosmic_ray")
STRATA = ("auto_real", "auto_bogus", "auto_satellite", "passed_rb_high", "passed_rb_low", "trail_candidate",
          "tracklet_high_confidence")


def auto_label_campaign(conn: sqlite3.Connection, campaign_id: int, mpc_truth_paths: list[Path] = ()) -> dict:
    mpc = {}
    for p in mpc_truth_paths:
        mpc.update(truth.mpc_truth(conn, p, campaign_id))
    rows = conn.execute("SELECT c.id, c.rejection_reason, c.match_status, c.on_streak, c.gaia_source_id FROM candidates c "
                        "JOIN jobs j ON j.id = c.job_id WHERE j.campaign_id = ?", (campaign_id,)).fetchall()
    updates, counts = [], {"real": 0, "bogus": 0, "satellite": 0, None: 0}
    for r in rows:
        reasons = set(filter(None, (r["rejection_reason"] or "").split(";")))
        label, why = None, None
        if r["id"] in mpc:
            label, why = "real", f"MPC astrometry of {mpc[r['id']]}"
        elif r["match_status"] == "known_asteroid":
            label, why = "real", "known asteroid: position and motion agree"
        elif r["on_streak"] == 1:
            label, why = "satellite", "on a satellite/aircraft/meteor streak"
        elif reasons & set(UNAMBIGUOUS_BOGUS):
            label, why = "bogus", "H1: " + ",".join(sorted(reasons & set(UNAMBIGUOUS_BOGUS)))
        elif "dipole" in reasons and (r["gaia_source_id"] is not None or "bright_star" in reasons):
            label, why = "bogus", "H1: dipole on a star"
        counts[label] += 1
        updates.append((label, why, r["id"]))
    conn.executemany("UPDATE candidates SET auto_label = ?, auto_label_reason = ? WHERE id = ?", updates)
    conn.commit()
    return {("unlabelled" if k is None else k): v for k, v in counts.items()}


def _stratum_ids(conn, campaign_ids, stratum) -> list[int]:
    camp = ",".join(str(int(c)) for c in campaign_ids)
    base = f"SELECT c.id FROM candidates c JOIN jobs j ON j.id = c.job_id WHERE j.campaign_id IN ({camp})"
    q = {
        "auto_real": base + " AND c.auto_label = 'real'",
        "auto_bogus": base + " AND c.auto_label = 'bogus'",
        "auto_satellite": base + " AND c.auto_label = 'satellite'",
        "passed_rb_high": base + " AND c.auto_label IS NULL AND c.rejection_reason = '' AND c.rb_score >= 0.5",
        "passed_rb_low": base + " AND c.auto_label IS NULL AND c.rejection_reason = '' AND c.rb_score < 0.5 AND c.trail_candidate = 0",
        "trail_candidate": base + " AND c.auto_label IS NULL AND c.trail_candidate = 1",
        "tracklet_high_confidence": base + " AND c.auto_label IS NULL AND c.id IN (SELECT m.candidate_id FROM tracklet_members m "
                                           "JOIN tracklets t ON t.id = m.tracklet_id WHERE t.confidence = 'high' AND t.kind = 'intra_night')",
    }[stratum]
    return [r[0] for r in conn.execute(q + " ORDER BY c.id")]


def build_review_queue(conn: sqlite3.Connection, campaign_ids: list[int], size: int, seed: int) -> dict:
    """Equal allocation over the strata (a stratum with fewer candidates gives its leftover to the
    others), reproducible from the seed. Replaces the previous queue; reviewed labels are kept."""
    rng = random.Random(seed)
    pools = {s: _stratum_ids(conn, campaign_ids, s) for s in STRATA}
    take, remaining, open_strata = {s: 0 for s in STRATA}, size, [s for s in STRATA if pools[s]]
    while remaining > 0 and open_strata:
        share = max(1, remaining // len(open_strata))
        for s in list(open_strata):
            n = min(share, len(pools[s]) - take[s], remaining)
            take[s] += n
            remaining -= n
            if take[s] >= len(pools[s]):
                open_strata.remove(s)
            if remaining <= 0:
                break
    camp = ",".join(str(int(c)) for c in campaign_ids)          # only these campaigns' queue is replaced
    conn.execute(f"DELETE FROM review_queue WHERE candidate_id IN (SELECT c.id FROM candidates c JOIN jobs j ON j.id = c.job_id "
                 f"WHERE j.campaign_id IN ({camp}))")
    chosen = set()
    for s in STRATA:
        picks = [i for i in rng.sample(pools[s], len(pools[s])) if i not in chosen][:take[s]]
        chosen.update(picks)
        conn.executemany("INSERT INTO review_queue (candidate_id, stratum, seed) VALUES (?, ?, ?)", [(i, s, seed) for i in picks])
    conn.commit()
    return {s: take[s] for s in STRATA} | {"pool_sizes": {s: len(pools[s]) for s in STRATA}}


def agreement(conn: sqlite3.Connection) -> dict:
    """User label vs automatic label on reviewed candidates: approved ~ real, rejected ~ bogus."""
    rows = conn.execute("SELECT auto_label, label FROM candidates WHERE label IS NOT NULL AND auto_label IN ('real', 'bogus')").fetchall()
    m = {}
    for a, u in rows:
        m[f"auto {a} / user {u}"] = m.get(f"auto {a} / user {u}", 0) + 1
    agree = sum(1 for a, u in rows if (a, u) in (("real", "approved"), ("bogus", "rejected")))
    return {"reviewed_with_auto_label": len(rows), "agreement": None if not rows else round(agree / len(rows), 3), "matrix": m}
