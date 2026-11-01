#!/usr/bin/env python
"""Batched cross-referencing of a campaign (amendment A7): per frame, the stored SkyBoT objects
(scripts/known_objects.py) and Gaia stars (scripts/fetch_quadrant_stars.py), matched locally;
known_asteroid only with position AND motion agreement (A7.2). No network call per candidate.

    .venv/bin/python scripts/crossref_campaign.py --campaign phaethon-2021-01
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.crossref import batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    args = parser.parse_args()
    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    campaign = db.get_campaign(conn, args.campaign)
    if campaign is None:
        sys.exit(f"no campaign {args.campaign!r}")
    t0, totals = time.time(), {}
    for job in conn.execute("SELECT * FROM jobs WHERE campaign_id = ? AND status = 'detected' ORDER BY id", (campaign["id"],)).fetchall():
        counts = batch.crossref_job(conn, job, config["cross_reference"], config["filtering"]["gaia_g_max"])
        for k, v in counts.items():
            totals[k] = totals.get(k, 0) + v
    n = sum(totals.values())
    print(f"[crossref_campaign] {args.campaign}: {n} candidates in {time.time() - t0:.1f} s: "
          + ", ".join(f"{k} {v} ({100 * v / n:.1f}%)" for k, v in sorted(totals.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
