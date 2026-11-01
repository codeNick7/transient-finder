#!/usr/bin/env python
"""Cross-night tracklet linking over candidates for one patch+band, gated by the mandatory
find-asteroids memory pre-flight check (docs/plan Phase 3 #1 risk).

Example (deliberately conservative window against the real noisy Phase 2 candidates):
    .venv/bin/python scripts/link_tracklets.py --patch-id test-patch-1 --filtercode zr \\
        --ra 30.0 --dec 10.0 --radius-arcsec 300 \\
        --velocity-min 0 --velocity-max 1.5 --angle-min 0 --angle-max 360 \\
        --dx-arcsec 2 --num-results 10
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import astropy.units as u
import numpy as np
from astropy.table import Table

from transient_finder import config as config_module
from transient_finder import db, sky
from transient_finder.linking import tiling
from transient_finder.linking.run import config_hash

LINKER = "find_asteroids_v1"
from transient_finder.linking.find_asteroids_client import link_tracklets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-id", required=True)
    parser.add_argument("--filtercode", required=True)
    parser.add_argument("--ra", type=float, required=True)
    parser.add_argument("--dec", type=float, required=True)
    parser.add_argument("--radius-arcsec", type=float, required=True)
    parser.add_argument("--velocity-min", type=float, required=True, help="deg/day")
    parser.add_argument("--velocity-max", type=float, required=True, help="deg/day")
    parser.add_argument("--angle-min", type=float, required=True, help="deg")
    parser.add_argument("--angle-max", type=float, required=True, help="deg")
    parser.add_argument("--dx-arcsec", type=float, required=True)
    parser.add_argument("--num-results", type=int, required=True)
    args = parser.parse_args()

    config = config_module.load_config()
    max_ram_gb = config["find_asteroids"]["max_estimated_ram_gb"]

    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)

    # Idempotent (review B5, amendment A6.6): a re-run with the same arguments replaces the
    # tracklets of the previous identical run instead of adding duplicates.
    chash = config_hash(vars(args), LINKER)
    previous = [r[0] for r in conn.execute("SELECT id FROM tracklets WHERE linker = ? AND config_hash = ?", (LINKER, chash))]
    db.delete_tracklets(conn, previous)
    conn.commit()
    if previous:
        print(f"[link_tracklets] replaced {len(previous)} tracklet(s) of the previous identical run")

    tiles = tiling.tile_patch(args.ra, args.dec, args.radius_arcsec, args.radius_arcsec)
    print(f"[link_tracklets] {len(tiles)} tile(s)")

    total_tracklets = 0
    for tile in tiles:
        # wrap-safe, cos(Dec)-aware box (review B7)
        where, params = sky.box_sql(tile["ra"], tile["dec"], tile["radius_arcsec"] / 3600.0)
        rows = conn.execute(
            "SELECT id, ra, dec, epoch_mid_mjd FROM candidates WHERE patch_id = ? AND filtercode = ? "
            f"AND epoch_mid_mjd IS NOT NULL AND {where}",
            [args.patch_id, args.filtercode, *params],
        ).fetchall()
        print(f"[link_tracklets] tile ra={tile['ra']:.4f} dec={tile['dec']:.4f}: "
              f"{len(rows)} candidate(s)")
        if len(rows) < 2:
            continue

        catalog = Table()
        catalog["ra"] = [r["ra"] for r in rows]
        catalog["dec"] = [r["dec"] for r in rows]
        catalog["time"] = [r["epoch_mid_mjd"] for r in rows]  # mid-exposure (amendment T2)
        ids = np.array([r["id"] for r in rows])

        try:
            tracklets = link_tracklets(
                catalog, ids,
                velocity_range=(args.velocity_min * u.deg / u.day, args.velocity_max * u.deg / u.day),
                angle_range=(args.angle_min * u.deg, args.angle_max * u.deg),
                dx=args.dx_arcsec * u.arcsec,
                num_results=args.num_results,
                max_ram_gb=max_ram_gb,
            )
        except MemoryError as exc:
            print(f"[link_tracklets] tile refused by pre-flight gate: {exc}")
            continue

        for t in tracklets:
            cur = conn.execute(
                """
                INSERT INTO tracklets
                    (patch_id, filtercode, vra, vdec, ra_0, dec_0, ra_ref, dec_ref,
                     tref, tmin, tmax, sigma_vra, sigma_vdec, n, n1, n2, n5, n10, candidate_ids,
                     kind, linker, config_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'cross_night_hough', ?, ?)
                """,
                (
                    args.patch_id, args.filtercode, t["vra"], t["vdec"], t["ra_0"], t["dec_0"],
                    t["ra_ref"], t["dec_ref"], t["tref"], t["tmin"], t["tmax"], t["sigma_vra"],
                    t["sigma_vdec"], t["n"], t["n1"], t["n2"], t["n5"], t["n10"],
                    json.dumps(t["candidate_ids"]),  # legacy copy; tracklet_members is authoritative
                    LINKER, chash,
                ),
            )
            db.add_tracklet_members(conn, cur.lastrowid, t["candidate_ids"])
        conn.commit()
        print(f"[link_tracklets] tile: {len(tracklets)} tracklet(s)")
        total_tracklets += len(tracklets)

    print(f"[link_tracklets] {total_tracklets} tracklet(s) total")


if __name__ == "__main__":
    main()
