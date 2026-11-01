#!/usr/bin/env python
"""Score every unscored candidate for one patch+band with braai (real/bogus CNN).

Example:
    .venv/bin/python scripts/classify_candidates.py --patch-id test-patch-1 --filtercode zr
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from astropy.io import fits

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.classification.braai_client import load_model, score_cutouts
from transient_finder.classification.cutouts import build_triplet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-id", required=True)
    parser.add_argument("--filtercode", required=True)
    args = parser.parse_args()

    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)

    rows = conn.execute(
        "SELECT * FROM candidates WHERE patch_id = ? AND filtercode = ? AND rb_score IS NULL "
        "AND science_image_path IS NOT NULL",
        (args.patch_id, args.filtercode),
    ).fetchall()
    print(f"[classify_candidates] {len(rows)} unscored candidate(s)")
    if not rows:
        return

    by_job = defaultdict(list)
    for row in rows:
        by_job[row["job_id"]].append(row)

    model = load_model()

    scored = 0
    for job_id, job_rows in by_job.items():
        # Cache each job's FITS arrays once — a job can have thousands of candidates, re-reading
        # a 37MB science FITS per candidate would be absurd.
        science_data = fits.getdata(job_rows[0]["science_image_path"])
        template_data = fits.getdata(job_rows[0]["template_image_path"])
        diff_data = fits.getdata(job_rows[0]["diff_image_path"])

        triplets = np.stack(
            [
                build_triplet(science_data, template_data, diff_data, row["x_image"], row["y_image"])
                for row in job_rows
            ]
        )
        scores = score_cutouts(model, triplets)

        for row, score in zip(job_rows, scores):
            conn.execute(
                "UPDATE candidates SET rb_score = ?, rb_scored_at = datetime('now') WHERE id = ?",
                (float(score), row["id"]),
            )
        conn.commit()
        scored += len(job_rows)
        print(f"[classify_candidates] job {job_id}: {len(job_rows)} candidate(s) scored "
              f"(mean={scores.mean():.3f}, max={scores.max():.3f})")

    print(f"[classify_candidates] {scored} total scored")


if __name__ == "__main__":
    main()
