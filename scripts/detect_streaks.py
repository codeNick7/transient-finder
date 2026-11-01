#!/usr/bin/env python
"""Satellite / aircraft / meteor streaks (amendment S2-S4) for every detected frame of a campaign:
our Hough detector on the difference image + ZTF's bit-0 mask -> streaks table; candidates on a
streak footprint get on_streak = 1 (H1 filter 'satellite_streak'). Run BEFORE filter_candidates.py
(or re-apply it with --reapply-only afterwards). Re-running replaces each frame's streaks.

    .venv/bin/python scripts/detect_streaks.py --campaign phaethon-2021-01
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.streaks import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--force", action="store_true", help="re-detect frames already checked")
    args = parser.parse_args()
    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    campaign = db.get_campaign(conn, args.campaign)
    if campaign is None:
        sys.exit(f"no campaign {args.campaign!r}")
    total = {"streaks": 0, "on_streak": 0}
    for job in conn.execute("SELECT * FROM jobs WHERE campaign_id = ? AND status = 'detected' ORDER BY id", (campaign["id"],)).fetchall():
        if job["streaks_checked_at"] and not args.force:
            continue
        r = run.run_job(conn, job, config["streaks"])
        if r["streaks"]:
            print(f"[detect_streaks] job {job['id']}: {r}")
        total["streaks"] += r["streaks"]
        total["on_streak"] += r["on_streak"]
    print(f"[detect_streaks] {args.campaign}: {total}")


if __name__ == "__main__":
    main()
