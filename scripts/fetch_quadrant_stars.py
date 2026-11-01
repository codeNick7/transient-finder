#!/usr/bin/env python
"""Cache Gaia DR3 stars for every ZTF quadrant a campaign's detected frames cover - one
asynchronous ADQL query per quadrant (~2 min each, measured), re-used by every frame of that
quadrant (positions propagated to each frame's epoch on use). Idempotent: covered quadrants are
skipped. Used by the H1 bright-star filter and A7 star matching.

    .venv/bin/python scripts/fetch_quadrant_stars.py --campaign phaethon-2021-01
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astropy.io import fits

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.crossref import quadrant_stars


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
    g_max = config["filtering"]["gaia_g_max"]
    queried = 0
    for job in conn.execute("SELECT * FROM jobs WHERE campaign_id = ? AND status = 'detected' ORDER BY id", (campaign["id"],)).fetchall():
        if quadrant_stars.ensure_quadrant_stars(conn, job, fits.getheader(job["raw_fits_path"]), g_max):
            queried += 1
            n = conn.execute("SELECT n_rows FROM quadrant_star_queries WHERE field=? AND ccdid=? AND qid=?",
                             (job["field"], job["ccdid"], job["qid"])).fetchone()[0]
            print(f"[fetch_quadrant_stars] quadrant {job['field']}/{job['ccdid']}/{job['qid']}: {n} stars (G < {g_max})")
    print(f"[fetch_quadrant_stars] {args.campaign}: {queried} quadrant query(ies) made")


if __name__ == "__main__":
    main()
