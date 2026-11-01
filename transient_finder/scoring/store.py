"""Score tracklets with digest2 and store the result (tracklet_scores) - one tracklet's failure is
stored as its error and never aborts the batch."""
import json
import sqlite3

from transient_finder import db
from transient_finder.scoring.digest2_client import build_observations, score_tracklets


def score_and_store(conn: sqlite3.Connection, tracklet_ids: list[int], obscode: str, threshold: float) -> dict:
    if not tracklet_ids:
        return {"scored": 0, "failed": 0}
    lists = []
    for tid in tracklet_ids:
        ids = db.tracklet_candidate_ids(conn, tid)
        rows = conn.execute(f"SELECT * FROM candidates WHERE id IN ({','.join('?' * len(ids))})", ids).fetchall()
        lists.append(build_observations(rows, obscode))
    scored = failed = 0
    for tid, (result, error) in zip(tracklet_ids, score_tracklets(lists)):
        conn.execute("DELETE FROM tracklet_scores WHERE tracklet_id = ?", (tid,))
        if error is not None:
            conn.execute("INSERT INTO tracklet_scores (tracklet_id, worth_review, error) VALUES (?, 0, ?)", (tid, error))
            failed += 1
            continue
        neo = result.noid.NEO
        conn.execute("INSERT INTO tracklet_scores (tracklet_id, raw_json, noid_json, neo_score, top_class, rms, rms_prime, "
                     "worth_review) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                     (tid, json.dumps(dict(result.raw.items())), json.dumps(dict(result.noid.items())), neo,
                      result.top_class, result.rms, result.rms_prime, int(neo >= threshold)))
        scored += 1
    conn.commit()
    return {"scored": scored, "failed": failed}
