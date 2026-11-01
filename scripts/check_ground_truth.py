#!/usr/bin/env python
"""Report the nearest real candidates row to a known real-object ground-truth RA/Dec, and the
angular separation - a direct pass/fail signal for "did the pipeline actually detect this real
object", reusable for any future real validation case.

Truth positions carry their own time tag (MPC I41 times are shutter-open; our candidates are at
mid-exposure - amendment V14/V15). Pass --truth-mjd and the object's on-sky rates to move the
truth position to EACH candidate's own mid-exposure epoch before measuring separation;
without them the comparison is position-only and the report says so.

Example (2024 YR4, rates from SkyBoT):
    .venv/bin/python scripts/check_ground_truth.py --patch-id yr4-2024-validation \\
        --filtercode zi --night 2024-12-27 --ra 132.984067 --dec 0.507861 --radius-arcsec 10 \\
        --truth-mjd 60671.421285 --ra-rate -865.4 --dec-rate 697.3
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astropy.time import Time

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.timeline import shift_by_rate


def angular_separation_arcsec(ra1, dec1, ra2, dec2) -> float:
    ra1_r, dec1_r, ra2_r, dec2_r = map(math.radians, (ra1, dec1, ra2, dec2))
    cos_sep = (
        math.sin(dec1_r) * math.sin(dec2_r)
        + math.cos(dec1_r) * math.cos(dec2_r) * math.cos(ra1_r - ra2_r)
    )
    cos_sep = max(-1.0, min(1.0, cos_sep))
    return math.degrees(math.acos(cos_sep)) * 3600.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-id", required=True)
    parser.add_argument("--filtercode", required=True)
    parser.add_argument("--night", required=True, help="YYYY-MM-DD")
    parser.add_argument("--ra", type=float, required=True)
    parser.add_argument("--dec", type=float, required=True)
    parser.add_argument("--radius-arcsec", type=float, default=30.0,
                         help="only report candidates within this radius (default 30\")")
    parser.add_argument("--truth-mjd", type=float, help="UTC MJD the truth position refers to")
    parser.add_argument("--ra-rate", type=float, help="arcsec/hour, dRA*cos(Dec)")
    parser.add_argument("--dec-rate", type=float, help="arcsec/hour")
    args = parser.parse_args()
    timed = [args.truth_mjd, args.ra_rate, args.dec_rate]
    if any(v is not None for v in timed) and not all(v is not None for v in timed):
        parser.error("--truth-mjd, --ra-rate and --dec-rate must be given together")
    epoch_corrected = all(v is not None for v in timed)

    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])

    rows = conn.execute(
        "SELECT * FROM candidates WHERE patch_id = ? AND filtercode = ? AND night = ?",
        (args.patch_id, args.filtercode, args.night),
    ).fetchall()
    print(f"[check_ground_truth] {len(rows)} candidate(s) on {args.night} to search")

    best = None
    for row in rows:
        truth_ra, truth_dec = args.ra, args.dec
        if epoch_corrected:
            if row["epoch_mid_mjd"] is None:
                continue  # cannot put this candidate on a common epoch - not compared
            truth_ra, truth_dec = shift_by_rate(
                args.ra, args.dec, args.ra_rate, args.dec_rate,
                Time(args.truth_mjd, format="mjd", scale="utc"),
                Time(row["epoch_mid_mjd"], format="mjd", scale="utc"))
        sep = angular_separation_arcsec(truth_ra, truth_dec, row["ra"], row["dec"])
        if best is None or sep < best[0]:
            best = (sep, row)

    if best is None:
        print("[check_ground_truth] no candidates found for this night/band at all")
        return

    sep, row = best
    within = sep <= args.radius_arcsec
    print(f"[check_ground_truth] nearest candidate: id={row['id']} ra={row['ra']:.6f} "
          f"dec={row['dec']:.6f} mag_auto={row['mag_auto']:.2f} separation={sep:.2f}\" "
          f"{'WITHIN' if within else 'OUTSIDE'} the {args.radius_arcsec}\" radius "
          f"({'epoch-corrected to the candidate mid-exposure' if epoch_corrected else 'position-only, no epoch correction'})")


if __name__ == "__main__":
    main()
