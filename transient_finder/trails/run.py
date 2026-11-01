"""H5 per frame: trail candidates (H1) -> fragment merging -> length / angle / sky rate -> stadium
photometry, aperture-corrected on the frame's empirical PSF. `measure_frame` is shared by the real
run and the injection validation, so both measure with identical code."""
import sqlite3
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from transient_finder.detection import sextractor
from transient_finder.filtering import calibration
from transient_finder.trails import measure

PIXSCALE = 1.012


def frame_psf(science_path: Path, header: fits.Header, workdir: Path) -> np.ndarray:
    """The frame's empirical PSF from isolated, unsaturated stars of its own science image."""
    stars = sextractor.run_sextractor(science_path, workdir / f"psf_{science_path.stem}.cat", gain=float(header["GAIN"]),
                                      saturate=float(header["SATURATE"]), mag_zeropoint=float(header["MAGZP"]),
                                      seeing_fwhm=float(header["SEEING"]))
    science = fits.getdata(science_path)
    ok = (stars["FLAGS"] == 0) & (stars["CLASS_STAR"] >= 0.9)
    xy = [(float(s["X_IMAGE"]), float(s["Y_IMAGE"])) for s in stars[ok]
          if science[int(round(s["Y_IMAGE"])) - 1, int(round(s["X_IMAGE"])) - 1] < 0.5 * float(header["SATURATE"])]
    return calibration.empirical_psf(science, xy)


def measure_frame(cands: list[dict], seeds: list[int], diff: np.ndarray, header: fits.Header, psf: np.ndarray,
                  cfg: dict) -> list[dict]:
    """cands: dicts with x_image, y_image, a_image, b_image, theta_image; seeds: indices into cands
    (brightest first). Returns trails with members as indices into cands."""
    if not seeds:
        return []
    seeing_px = float(header["SEEING"]) / float(header.get("PIXSCALE", PIXSCALE))
    arr = lambda k: np.array([c[k] for c in cands], dtype=float)
    a, b = arr("a_image"), arr("b_image")
    trails = measure.merge_fragments(seeds, arr("x_image"), arr("y_image"), a, b, arr("theta_image"),
                                     np.where(b > 0, a / np.where(b > 0, b, 1), np.inf), seeing_px, cfg)
    for t in trails:  # measured moment-length bias (scripts/validate_trails.py)
        t["length_px"] *= cfg.get("length_correction", 1.0)
    radius = cfg["aperture_fwhm"] * seeing_px
    wcs = WCS(header)
    for t in trails:
        ap_corr = measure.aperture_correction(psf, radius, t["length_px"], t["theta_deg"])
        t["flux"], t["npix"] = measure.trail_flux(diff, t, radius, ap_corr)
        t["mag"] = float(-2.5 * np.log10(t["flux"]) + float(header["MAGZP"])) if t["flux"] > 0 else None
        t.update(measure.sky_motion(wcs, t, float(header["EXPTIME"])))
        sky = wcs.pixel_to_world(t["x"] - 1, t["y"] - 1)
        t["ra"], t["dec"] = float(sky.ra.deg), float(sky.dec.deg)
        t["aperture_radius_px"], t["aperture_correction"] = radius, ap_corr
    return trails


def run_job(conn: sqlite3.Connection, job: sqlite3.Row, cfg: dict, workdir: Path) -> int:
    rows = [dict(r) for r in conn.execute("SELECT * FROM candidates WHERE job_id = ? ORDER BY flux_auto DESC", (job["id"],))]
    conn.execute("DELETE FROM trails WHERE job_id = ?", (job["id"],))
    excluded = set(cfg["exclude_reasons"])
    pool = [r for r in rows if r["rejection_reason"] is not None and not (set(r["rejection_reason"].split(";")) & excluded)]
    seeds = [i for i, r in enumerate(pool) if r["trail_candidate"] and r["rejection_reason"] == ""]
    if not seeds:
        conn.commit()
        return 0
    header = fits.getheader(pool[0]["science_image_path"])
    psf = frame_psf(Path(pool[0]["science_image_path"]), header, workdir)
    trails = measure_frame(pool, seeds, fits.getdata(pool[0]["diff_image_path"]).astype(np.float32), header, psf, cfg)
    for t in trails:
        cur = conn.execute(
            """INSERT INTO trails (job_id, seed_candidate_id, x_image, y_image, ra, dec, epoch_mid_mjd, length_px, theta_deg,
                   pa_deg_mod180, length_arcsec, rate_arcsec_h, n_fragments, flux, mag, aperture_radius_px, aperture_correction)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (job["id"], pool[t["members"][0]]["id"], t["x"], t["y"], t["ra"], t["dec"], job["epoch_mid_mjd"], t["length_px"],
             t["theta_deg"], t["pa_deg_mod180"], t["length_arcsec"], t["rate_arcsec_h"], t["n_fragments"], t["flux"], t["mag"],
             t["aperture_radius_px"], t["aperture_correction"]))
        conn.executemany("INSERT INTO trail_members (trail_id, candidate_id) VALUES (?, ?)",
                         [(cur.lastrowid, pool[m]["id"]) for m in t["members"]])
    conn.commit()
    return len(trails)
