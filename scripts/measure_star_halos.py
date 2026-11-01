#!/usr/bin/env python
"""Measure, from our own data, how far around a Gaia star of a given magnitude the candidate
density stays above the frame background (residuals, halos, ghosts, diffraction spikes of
imperfectly subtracted stars) - the bright-star exclusion radius per magnitude bin (H1.5).
Uses the per-quadrant Gaia cache (fetch_quadrant_stars.py) at each frame's own epoch. Writes a
JSON report; the table is copied into config `filtering.bright_star_radii` by hand.

    .venv/bin/python scripts/measure_star_halos.py --report docs/validation/star_halos.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.crossref import quadrant_stars
from transient_finder.detection.hotpants import HOTPANTS_FILL_VALUE
from transient_finder.filtering import calibration

G_BINS = [(-5, 8), (8, 9), (9, 10), (10, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 16)]
EDGES_ARCSEC = np.array([0, 2, 4, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150.0])
PIXSCALE = 1.012


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--factor", type=float, default=2.0, help="density excess over background defining the zone")
    args = parser.parse_args()
    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    edges_px = EDGES_ARCSEC / PIXSCALE
    counts = {b: np.zeros(len(edges_px) - 1) for b in G_BINS}
    areas = {b: np.zeros(len(edges_px) - 1) for b in G_BINS}
    n_stars = {b: 0 for b in G_BINS}
    total_cands, total_area, frames, skipped = 0, 0, 0, []
    jobs = conn.execute("SELECT * FROM jobs WHERE status = 'detected' ORDER BY id").fetchall()
    for job in jobs:
        if conn.execute("SELECT 1 FROM quadrant_star_queries WHERE field=? AND ccdid=? AND qid=?",
                        (job["field"], job["ccdid"], job["qid"])).fetchone() is None:
            skipped.append(job["id"])
            continue
        c0 = conn.execute("SELECT diff_image_path FROM candidates WHERE job_id = ? LIMIT 1", (job["id"],)).fetchone()
        if c0 is None:
            continue
        diff = fits.getdata(c0["diff_image_path"])
        usable = (diff != HOTPANTS_FILL_VALUE) & np.isfinite(diff)
        wcs = WCS(fits.getheader(job["raw_fits_path"]))
        cand = np.array([(r["x_image"], r["y_image"]) for r in conn.execute(
            "SELECT x_image, y_image FROM candidates WHERE job_id = ?", (job["id"],))])
        total_cands += len(cand)
        total_area += int(usable.sum())
        frames += 1
        stars = quadrant_stars.stars_at_epoch(conn, job, job["epoch_mid_mjd"], g_max=G_BINS[-1][1])
        if not stars:
            continue
        sx, sy = wcs.world_to_pixel(SkyCoord([s["ra_epoch"] for s in stars], [s["dec_epoch"] for s in stars], unit="deg"))
        g = np.array([s["g_mag"] for s in stars], dtype=float)
        xy = np.c_[sx + 1, sy + 1]
        inside = (xy[:, 0] >= 1) & (xy[:, 0] <= diff.shape[1]) & (xy[:, 1] >= 1) & (xy[:, 1] <= diff.shape[0])
        for b in G_BINS:
            sel = inside & (g >= b[0]) & (g < b[1])
            c, a = calibration.radial_counts(xy[sel], cand, edges_px, usable)
            counts[b] += c
            areas[b] += a
            n_stars[b] += int(sel.sum())
    background = total_cands / total_area
    out = {"frames": frames, "skipped_no_gaia": skipped, "background_per_px": background, "factor": args.factor,
           "edges_arcsec": EDGES_ARCSEC.tolist(), "bins": {}}
    radii = []
    for b in G_BINS:
        with np.errstate(invalid="ignore", divide="ignore"):
            prof = counts[b] / areas[b]
        r_px = calibration.exclusion_radius(prof, edges_px, background, args.factor, area=areas[b])
        r_arcsec = round(r_px * PIXSCALE, 1)
        out["bins"][f"{b[0]}-{b[1]}"] = {"n_stars": n_stars[b], "radius_arcsec": r_arcsec,
                                         "density_over_background": [None if not np.isfinite(v) else round(v / background, 2) for v in prof],
                                         "expected_background_counts": [round(float(a * background), 1) for a in areas[b]]}
        if r_arcsec > 0:
            radii.append([b[1], r_arcsec])
    out["bright_star_radii"] = radii
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(out, indent=1))
    for k, v in out["bins"].items():
        print(f"G {k:7s} stars {v['n_stars']:5d} radius {v['radius_arcsec']:6.1f}\"  excess {v['density_over_background'][:8]}")
    print(f"[measure_star_halos] bright_star_radii = {radii}; skipped (no Gaia cache): {skipped or 'none'}")


if __name__ == "__main__":
    main()
