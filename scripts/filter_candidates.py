#!/usr/bin/env python
"""Classical false-positive filters (amendment H1) for every detected frame of a campaign:
per-candidate metrics following ZTF's own definitions (ZTF bit-mask nbad, nneg, sumrat, S/N,
elongation, FWHM vs seeing, edge distance, astroscrappy cosmic rays, Gaia bright stars), then
the config thresholds -> candidates.rejection_reason ('' = passed) and trail_candidate.

    .venv/bin/python scripts/filter_candidates.py --campaign phaethon-2021-01
    .venv/bin/python scripts/filter_candidates.py --campaign phaethon-2021-01 --reapply-only
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.filtering import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--recompute", action="store_true", help="recompute metrics even where stored")
    parser.add_argument("--reapply-only", action="store_true",
                        help="only re-apply the config thresholds to stored metrics (no image I/O)")
    args = parser.parse_args()
    config = config_module.load_config()
    cfg = config["filtering"]
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    campaign = db.get_campaign(conn, args.campaign)
    if campaign is None:
        sys.exit(f"no campaign {args.campaign!r}")
    jobs = conn.execute("SELECT * FROM jobs WHERE campaign_id = ? AND status = 'detected' ORDER BY id",
                        (campaign["id"],)).fetchall()
    totals = {}
    for job in jobs:
        missing = conn.execute("SELECT COUNT(*) FROM candidates c LEFT JOIN candidate_metrics m ON m.candidate_id = c.id "
                               "WHERE c.job_id = ? AND m.candidate_id IS NULL", (job["id"],)).fetchone()[0]
        if not args.reapply_only and (args.recompute or missing):
            run.compute_job(conn, job, cfg)
        elif missing:
            print(f"[filter] job {job['id']}: {missing} candidate(s) have no metrics - run without --reapply-only")
        counts = run.reapply_job(conn, job["id"], cfg)
        print(run.summary_line(job["id"], counts))
        for k, v in counts.items():
            totals[k] = totals.get(k, 0) + v
    print(f"[filter] campaign {args.campaign}: {len(jobs)} frame(s) " + run.json.dumps(totals))


if __name__ == "__main__":
    main()
