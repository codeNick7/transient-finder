#!/usr/bin/env python
"""Trailed sources (amendment H5) for every detected frame of a campaign: H1 trail candidates ->
fragment merging -> length, angle, sky rate -> aperture-corrected stadium photometry -> trails.
Re-running replaces each frame's trails.

    .venv/bin/python scripts/measure_trails.py --campaign yr4-2024-validation
"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.trails import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--force", action="store_true", help="re-measure frames already measured")
    args = parser.parse_args()
    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    campaign = db.get_campaign(conn, args.campaign)
    if campaign is None:
        sys.exit(f"no campaign {args.campaign!r}")
    workdir = Path(tempfile.mkdtemp(prefix="tf_trails_", dir=config["storage"]["raw_data_root"]))
    total = 0
    try:
        for job in conn.execute("SELECT * FROM jobs WHERE campaign_id = ? AND status = 'detected' ORDER BY id",
                                (campaign["id"],)).fetchall():
            unfiltered = conn.execute("SELECT COUNT(*) FROM candidates WHERE job_id = ? AND rejection_reason IS NULL",
                                      (job["id"],)).fetchone()[0]
            if unfiltered:
                print(f"[measure_trails] job {job['id']}: REFUSED - {unfiltered} candidate(s) not filtered yet")
                continue
            if job["trails_measured_at"] and not args.force:
                continue
            n = run.run_job(conn, job, config["trails"], workdir)
            conn.execute("UPDATE jobs SET trails_measured_at = datetime('now') WHERE id = ?", (job["id"],))
            conn.commit()
            total += n
            print(f"[measure_trails] job {job['id']}: {n} trail(s)")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    print(f"[measure_trails] {args.campaign}: {total} trail(s)")


if __name__ == "__main__":
    main()
