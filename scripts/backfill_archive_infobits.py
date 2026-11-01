#!/usr/bin/env python
"""One-time: fill jobs.archive_infobits for jobs seeded before it was stored, from IRSA's search
metadata (the same query seed_jobs makes), matched by the frame's download URL. Read-only on
everything else. Jobs whose frame is not returned are reported, never guessed.

    .venv/bin/python scripts/backfill_archive_infobits.py --campaign phaethon-2021-01
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import astropy.units as u

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.ingestion import irsa_client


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
    window = db.campaign_window(campaign)
    jobs = conn.execute("SELECT * FROM jobs WHERE campaign_id = ? AND archive_infobits IS NULL", (campaign["id"],)).fetchall()
    found = {}
    for ra, dec in sorted({(j["ra"], j["dec"]) for j in jobs}):
        for f in irsa_client.search_science_frames(ra, dec, (window.start - 120 * u.s).iso, window.end.iso):
            found[irsa_client.frame_download_url(f)] = int(f["infobits"])
    missing = []
    for j in jobs:
        if j["irsa_frame_url"] in found:
            conn.execute("UPDATE jobs SET archive_infobits = ? WHERE id = ?", (found[j["irsa_frame_url"]], j["id"]))
        else:
            missing.append(j["id"])
    conn.commit()
    print(f"[backfill_archive_infobits] {len(jobs) - len(missing)} filled, not found in IRSA metadata: {missing}")


if __name__ == "__main__":
    main()
