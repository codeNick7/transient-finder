"""Apply the H1 classical filters to one detected frame: gather the frame products (difference,
science, template, ZTF bit-mask, astroscrappy cosmic-ray mask, Gaia bright stars at the frame's
epoch), compute and store per-candidate metrics, then store each candidate's outcome.

Two modes: `compute` (needs the images; recomputes metrics) and `reapply` (thresholds only, from
stored metrics - used after calibration or a config change; no image I/O)."""
import json
import sqlite3
from pathlib import Path

import astroscrappy
import numpy as np
import requests
from astropy.io import fits

from transient_finder.crossref import quadrant_stars
from transient_finder.filtering import filters, metrics
from transient_finder.ingestion import irsa_client
from transient_finder.quality import InvalidFrame

METRIC_COLUMNS = ("nbad", "nneg", "sumrat", "snr", "elong", "fwhm", "fwhm_ratio", "b_ratio", "trail_len_ratio", "mindedge",
                  "mask_or", "n_cr", "bright_star_g", "bright_star_sep_arcsec")
ZTF_PIXSCALE_ARCSEC = 1.012  # ZTF plate scale (header PIXSCALE on every science frame read so far)


def ensure_mask(conn: sqlite3.Connection, job: sqlite3.Row, shape: tuple[int, int], downloader=irsa_client.download_mask) -> Path | None:
    """The frame's ZTF bit-mask on disk beside the science file, or None if it cannot be
    obtained (reported; mask-based metrics are then NULL, never assumed clean)."""
    science = Path(job["raw_fits_path"])
    if not science.name.endswith("_sciimg.fits"):  # never derive a path that could be the science file itself
        print(f"[filter] job {job['id']}: {science.name} is not a ZTF _sciimg.fits file - mask metrics left NULL")
        return None
    dest = science.with_name(science.name[: -len("_sciimg.fits")] + "_mskimg.fits")
    try:
        downloader(job["irsa_frame_url"], dest, shape)
    except (InvalidFrame, ValueError, OSError, requests.RequestException) as exc:
        print(f"[filter] job {job['id']}: ZTF mask unavailable ({exc}) - mask metrics left NULL")
        return None
    conn.execute("UPDATE jobs SET mask_path = ? WHERE id = ?", (str(dest), job["id"]))
    # commit now: the caller next runs L.A.Cosmic and maybe a ~2 min Gaia query - an open write
    # transaction held across them locked out every other writer ('database is locked', measured
    # 2026-11-01 with a concurrent download)
    conn.commit()
    return dest


def cosmic_ray_mask(science: np.ndarray, header: fits.Header) -> np.ndarray:
    """L.A.Cosmic (van Dokkum 2001) via astroscrappy, with the frame's own detector values."""
    crmask, _ = astroscrappy.detect_cosmics(np.nan_to_num(science.astype(np.float32), nan=0.0),
                                            gain=float(header["GAIN"]), readnoise=float(header["READNOI"]),
                                            satlevel=float(header["SATURATE"]))
    return crmask


def compute_job(conn: sqlite3.Connection, job: sqlite3.Row, cfg: dict, *, downloader=irsa_client.download_mask,
                star_query=None) -> int:
    """Compute and store metrics for every candidate of a detected job; returns the count."""
    cands = [dict(r) for r in conn.execute("SELECT * FROM candidates WHERE job_id = ?", (job["id"],))]
    if not cands:
        return 0
    c0 = cands[0]
    header = fits.getheader(c0["science_image_path"])
    science = fits.getdata(c0["science_image_path"]).astype(np.float32)
    mask_path = ensure_mask(conn, job, science.shape, downloader) if "bad_pixels" in cfg.get("enabled", filters.FILTER_NAMES) \
        or "satellite_mask" in cfg.get("enabled", filters.FILTER_NAMES) else None
    frame = metrics.FrameData(
        diff=fits.getdata(c0["diff_image_path"]).astype(np.float32), science=science,
        template=fits.getdata(c0["template_image_path"]).astype(np.float32),
        mask=None if mask_path is None else fits.getdata(mask_path),
        cr_mask=cosmic_ray_mask(science, header) if "cosmic_ray" in cfg.get("enabled", filters.FILTER_NAMES) else None,
        seeing_px=float(header["SEEING"]) / float(header.get("PIXSCALE", ZTF_PIXSCALE_ARCSEC)))

    rows = [metrics.candidate_metrics(c, frame) for c in cands]
    radii = cfg.get("bright_star_radii")
    if radii:
        quadrant_stars.ensure_quadrant_stars(conn, job, header, cfg["gaia_g_max"], query=star_query)
        bright = quadrant_stars.stars_at_epoch(conn, job, job["epoch_mid_mjd"], cfg["bright_star_g_max"])
        g, sep = quadrant_stars.nearest_dominant_star(np.array([c["ra"] for c in cands]), np.array([c["dec"] for c in cands]),
                                                      bright, lambda gm: filters.bright_star_radius(gm, radii))
    else:
        g = sep = np.full(len(cands), np.nan)
    conn.execute("DELETE FROM candidate_metrics WHERE candidate_id IN (SELECT id FROM candidates WHERE job_id = ?)", (job["id"],))
    conn.executemany(
        f"INSERT INTO candidate_metrics (candidate_id, {', '.join(METRIC_COLUMNS)}) VALUES (?{', ?' * len(METRIC_COLUMNS)})",
        [(c["id"], *[m[k] for k in METRIC_COLUMNS[:-2]], None if np.isnan(gi) else float(gi), None if np.isnan(si) else float(si))
         for c, m, gi, si in zip(cands, rows, g, sep)])
    conn.commit()
    return len(cands)


def reapply_job(conn: sqlite3.Connection, job_id: int, cfg: dict) -> dict:
    """Store each candidate's filter outcome from its stored metrics; returns counts by reason."""
    rows = conn.execute(f"SELECT c.id, c.flags, c.on_streak, {', '.join('m.' + k for k in METRIC_COLUMNS)} FROM candidates c "
                        "JOIN candidate_metrics m ON m.candidate_id = c.id WHERE c.job_id = ?", (job_id,)).fetchall()
    counts = {"total": len(rows), "passed": 0, "trail_candidates": 0}
    updates = []
    for r in rows:
        reasons, trail = filters.evaluate(dict(r), r["flags"], cfg)
        for name in reasons:
            counts[name] = counts.get(name, 0) + 1
        counts["passed"] += not reasons
        counts["trail_candidates"] += trail
        updates.append((";".join(reasons), int(trail), r["id"]))
    conn.executemany("UPDATE candidates SET rejection_reason = ?, trail_candidate = ?, filtered_at = datetime('now') "
                     "WHERE id = ?", updates)
    conn.commit()
    return counts


def summary_line(job_id: int, counts: dict) -> str:
    return f"[filter] job {job_id}: " + json.dumps(counts)
