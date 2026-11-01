#!/usr/bin/env python
"""Score every unscored tracklet for one patch+band with digest2's NEO-likelihood classifier.

Example:
    .venv/bin/python scripts/score_tracklets.py --patch-id test-patch-1 --filtercode zr
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.scoring.digest2_client import build_observations, score_tracklets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-id", required=True)
    parser.add_argument("--filtercode", required=True)
    args = parser.parse_args()

    config = config_module.load_config()
    obscode = config["digest2"]["obscode"]
    threshold = config["digest2"]["neo_score_threshold"]

    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)

    rows = conn.execute(
        """
        SELECT * FROM tracklets
        WHERE patch_id = ? AND filtercode = ?
        AND id NOT IN (SELECT tracklet_id FROM tracklet_scores)
        """,
        (args.patch_id, args.filtercode),
    ).fetchall()
    print(f"[score_tracklets] {len(rows)} unscored tracklet(s)")
    if not rows:
        return

    observation_lists = []
    for row in rows:
        candidate_ids = db.tracklet_candidate_ids(conn, row["id"])
        placeholders = ",".join("?" * len(candidate_ids))
        candidate_rows = conn.execute(
            f"SELECT * FROM candidates WHERE id IN ({placeholders})", candidate_ids
        ).fetchall()
        observation_lists.append(build_observations(candidate_rows, obscode))

    results = score_tracklets(observation_lists)

    scored, failed = 0, 0
    for row, (result, error) in zip(rows, results):
        if error is not None:
            conn.execute(
                "INSERT INTO tracklet_scores (tracklet_id, worth_review, error) VALUES (?, 0, ?)",
                (row["id"], error),
            )
            print(f"[score_tracklets] tracklet {row['id']}: FAILED — {error}")
            failed += 1
            continue

        neo_score = result.noid.NEO
        conn.execute(
            """
            INSERT INTO tracklet_scores
                (tracklet_id, raw_json, noid_json, neo_score, top_class, rms, rms_prime,
                 worth_review)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["id"],
                json.dumps(dict(result.raw.items())),
                json.dumps(dict(result.noid.items())),
                neo_score,
                result.top_class,
                result.rms,
                result.rms_prime,
                int(neo_score >= threshold),
            ),
        )
        print(f"[score_tracklets] tracklet {row['id']}: NEO={neo_score:.2f} "
              f"top_class={result.top_class}")
        scored += 1
    conn.commit()
    print(f"[score_tracklets] {scored} scored, {failed} failed")


if __name__ == "__main__":
    main()
