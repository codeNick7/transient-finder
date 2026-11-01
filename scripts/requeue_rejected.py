#!/usr/bin/env python
"""Re-queue a campaign's 'rejected_quality' jobs after the quality policy changes (e.g. the
2026-10-31 decision to use ZTF bit-25 frames for astrometry). Nothing is accepted here: jobs go
back to 'pending' (never downloaded) or 'downloaded' (file on disk), and the authoritative
quality gate re-runs on the real FITS header in process_band.py, re-rejecting with the CURRENT
reason anything that still fails.

    .venv/bin/python scripts/requeue_rejected.py --campaign phaethon-2021-01
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transient_finder import config as config_module
from transient_finder import db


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
    rows = conn.execute("SELECT id, raw_fits_path FROM jobs WHERE campaign_id = ? AND status = 'rejected_quality'",
                        (campaign["id"],)).fetchall()
    for r in rows:
        on_disk = r["raw_fits_path"] is not None and Path(r["raw_fits_path"]).exists()
        conn.execute("UPDATE jobs SET status = ?, error = NULL, updated_at = datetime('now') WHERE id = ?",
                     ("downloaded" if on_disk else "pending", r["id"]))
    conn.commit()
    print(f"[requeue_rejected] {len(rows)} job(s) re-queued for re-evaluation: {[r['id'] for r in rows]}")


if __name__ == "__main__":
    main()
