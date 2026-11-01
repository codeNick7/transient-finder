#!/usr/bin/env python
"""Ground truth for a campaign (amendment A5.3): for every detected frame, ask SkyBoT which known
solar-system objects are ON the frame at its mid-exposure epoch and no fainter than the frame's
own MAGLIM (+ --mag-margin), store them in known_objects, then report detection recall: the
nearest candidate to each known object and whether it lies within --match-radius-arcsec.

    .venv/bin/python scripts/known_objects.py --campaign phaethon-2021-01
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from astropy.io import fits

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.crossref import known_objects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--match-radius-arcsec", type=float, default=3.0,
                        help="ZTF's own alert-stream match radius (docs/research §5a)")
    parser.add_argument("--mag-margin", type=float, default=0.0,
                        help="keep objects up to MAGLIM + margin (default: frame MAGLIM)")
    parser.add_argument("--skip-query", action="store_true", help="only re-report recall from stored truth")
    parser.add_argument("--only-missing", action="store_true", help="query SkyBoT only for frames never queried")
    args = parser.parse_args()

    config = config_module.load_config()
    obscode = config["cross_reference"]["obscode"]
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    campaign = db.get_campaign(conn, args.campaign)
    if campaign is None:
        sys.exit(f"no campaign {args.campaign!r}")
    jobs = conn.execute("SELECT * FROM jobs WHERE campaign_id = ? AND status = 'detected' ORDER BY epoch_mid_mjd",
                        (campaign["id"],)).fetchall()

    total, matched, seps = 0, 0, []
    for job in jobs:
        if not args.skip_query and not (args.only_missing and job["known_objects_queried_at"]):
            header = fits.getheader(job["raw_fits_path"])
            limit = float(header["MAGLIM"]) + args.mag_margin if "MAGLIM" in header else None
            objs = known_objects.query_frame(header, job["epoch_mid_mjd"], obscode, limit)
            known_objects.store(conn, job["id"], job["epoch_mid_mjd"], objs)
            conn.commit()
        known = conn.execute("SELECT * FROM known_objects WHERE job_id = ? ORDER BY v_mag", (job["id"],)).fetchall()
        cands = conn.execute("SELECT id, ra, dec FROM candidates WHERE job_id = ?", (job["id"],)).fetchall()
        result = known_objects.match_known_objects(known, cands, args.match_radius_arcsec)
        for k, m in zip(known, result):
            total += 1
            matched += m["matched"]
            if m["sep_arcsec"] is not None:
                seps.append(m["sep_arcsec"])
            print(f"[known_objects] job {job['id']} {job['night']}: {k['name']:<14} V={k['v_mag']:5.2f} "
                  f"nearest candidate {m['candidate_id']} at {m['sep_arcsec']:.2f}\" -> "
                  f"{'DETECTED' if m['matched'] else 'missed'}")
    if total:
        s = np.array(seps)
        print(f"[known_objects] recall {matched}/{total} = {matched / total:.1%} within "
              f"{args.match_radius_arcsec}\"; nearest-candidate separation median {np.median(s):.2f}\" "
              f"(matched: {', '.join(f'{x:.2f}' for x in sorted(s[s <= args.match_radius_arcsec])[:20])})")
    else:
        print("[known_objects] no known objects in these frames")


if __name__ == "__main__":
    main()
