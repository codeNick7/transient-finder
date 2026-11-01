"""S2-S4 per frame: streaks from our detector and from ZTF's bit-0 mask, merged when collinear,
stored with sky ends and the exposure interval; candidates on a streak footprint get on_streak = 1
(the H1 filter 'satellite_streak' then keeps them out of the non-satellite paths). S3: everything
here is >= min_length_px, i.e. moving > 24,000"/h - satellites, aircraft, meteors; asteroid
trails are far shorter and handled by H5, never masked."""
import sqlite3

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy import ndimage

from transient_finder.streaks import detect as D

PIXSCALE = 1.012
ZTF_SATELLITE_BIT = 0


def ztf_mask_streaks(mask: np.ndarray, min_length_px: float) -> list[dict]:
    """ZTF's own aircraft/satellite regions (bit 0) as line segments (principal axis of each
    8-connected region), FITS 1-indexed ends."""
    b0 = (mask.astype(np.int64) >> ZTF_SATELLITE_BIT) & 1
    lab, n = ndimage.label(b0, structure=np.ones((3, 3)))
    out = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        yy, xx = np.nonzero(lab[sl] == k)
        pts = np.c_[xx + sl[1].start, yy + sl[0].start].astype(float)
        if len(pts) < 3:
            continue
        c = pts.mean(axis=0)
        w, v = np.linalg.eigh(np.cov((pts - c).T))
        u = v[:, np.argmax(w)]
        t = (pts - c) @ u
        if t.max() - t.min() < min_length_px:
            continue
        a, b = c + u * t.min(), c + u * t.max()
        out.append({"x0": a[0] + 1, "y0": a[1] + 1, "x1": b[0] + 1, "y1": b[1] + 1,
                    "angle_deg": float(np.degrees(np.arctan2(u[1], u[0])) % 180.0), "length_px": float(t.max() - t.min()),
                    "width_fwhm_px": float(2 * np.sqrt(max(w.min(), 0)) * 2.3548), "peak_dn": None, "line_snr": None,
                    "source": "ztf_mask"})
    return out


ZTF_STAR_ARTIFACT_BITS = (5, 8, 12)   # ghost from bright source, saturated, halo (Supplement §10.3)


def star_artifact_fraction(mask: np.ndarray, streak: dict, dilate_px: int) -> float:
    """Fraction of the streak's footprint on ZTF's saturated / halo / ghost pixels (dilated).
    Real case (test-patch-1 jobs 4/6): a saturated star's bleed column + residual became 4 near-vertical
    'streaks' with 0.69-0.95 of their footprint on these bits; all 9 real streaks had 0.00."""
    m = mask.astype(np.int64)
    star = np.zeros(m.shape, dtype=bool)
    for b in ZTF_STAR_ARTIFACT_BITS:
        star |= ((m >> b) & 1) > 0
    if dilate_px:
        star = ndimage.binary_dilation(star, iterations=dilate_px)
    fp = D.footprint(m.shape, streak, 3)
    return float(star[fp].mean()) if fp.any() else 0.0


def _collinear(a: dict, b: dict, angle_tol: float, offset_tol: float) -> bool:
    d = abs(a["angle_deg"] - b["angle_deg"]) % 180.0
    if min(d, 180.0 - d) > angle_tol:
        return False
    u = np.array([np.cos(np.radians(a["angle_deg"])), np.sin(np.radians(a["angle_deg"]))])
    n = np.array([-u[1], u[0]])
    p = np.array([a["x0"], a["y0"]])
    return max(abs((np.array([b["x0"], b["y0"]]) - p) @ n), abs((np.array([b["x1"], b["y1"]]) - p) @ n)) <= offset_tol


def union(ours: list[dict], ztf: list[dict], cfg: dict) -> list[dict]:
    """Ours, with ZTF regions on the same line marked 'both' (ours keeps the geometry: ZTF masks
    only part of each streak); ZTF regions on no detected line are kept as 'ztf_mask'."""
    out = [{**s, "source": "ours"} for s in ours]
    for z in ztf:
        hit = [s for s in out if s["source"] in ("ours", "both") and _collinear(s, z, cfg["merge_angle_deg"], 2 * cfg["merge_offset_px"])]
        if hit:
            hit[0]["source"] = "both"
        else:
            out.append(z)
    return out


def run_job(conn: sqlite3.Connection, job: sqlite3.Row, cfg: dict) -> dict:
    c0 = conn.execute("SELECT diff_image_path FROM candidates WHERE job_id = ? LIMIT 1", (job["id"],)).fetchone()
    if c0 is None:
        return {"streaks": 0, "on_streak": 0}
    header = fits.getheader(job["raw_fits_path"])
    diff = fits.getdata(c0["diff_image_path"]).astype(np.float32)
    seeing_px = float(header["SEEING"]) / float(header.get("PIXSCALE", PIXSCALE))
    streaks = D.detect(diff, seeing_px, cfg)
    if job["mask_path"]:
        mask = fits.getdata(job["mask_path"])
        limit = cfg.get("max_star_artifact_fraction")
        if limit is not None:
            streaks = [s for s in streaks if star_artifact_fraction(mask, s, cfg["star_artifact_dilate_px"]) <= limit]
        streaks = union(streaks, ztf_mask_streaks(mask, cfg["min_length_px"]), cfg)
    else:
        streaks = [{**s, "source": "ours"} for s in streaks]
    wcs = WCS(header)
    t_open = Time(header["SHUTOPEN"].replace(" ", "T"), scale="utc").mjd
    t_close = Time(header["SHUTCLSD"].replace(" ", "T"), scale="utc").mjd
    # re-detection must not destroy identification or the user's confirmation (amendment A1 rule):
    # they move to the new streak on the same line
    carried = ("identified_norad", "identified_name", "ident_offset_arcsec", "ident_angle_diff_deg", "ident_status",
               "ident_detail", "user_label", "user_labeled_at", "pred_ra0", "pred_dec0", "pred_ra1", "pred_dec1", "pred_track_json")
    old_rows = [dict(r) for r in conn.execute("SELECT * FROM streaks WHERE job_id = ?", (job["id"],))]
    conn.execute("DELETE FROM streaks WHERE job_id = ?", (job["id"],))
    on = np.zeros(diff.shape, dtype=bool)
    for s in streaks:
        e0, e1 = wcs.pixel_to_world(s["x0"] - 1, s["y0"] - 1), wcs.pixel_to_world(s["x1"] - 1, s["y1"] - 1)
        cur = conn.execute(
            """INSERT INTO streaks (job_id, source, x0, y0, x1, y1, ra0, dec0, ra1, dec1, angle_deg, length_px,
                   width_fwhm_px, peak_dn, line_snr, shutter_open_mjd, shutter_close_mjd, classification)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'satellite_aircraft_or_meteor')""",
            (job["id"], s["source"], s["x0"], s["y0"], s["x1"], s["y1"], float(e0.ra.deg), float(e0.dec.deg),
             float(e1.ra.deg), float(e1.dec.deg), s["angle_deg"], s["length_px"], s.get("width_fwhm_px"), s.get("peak_dn"),
             s.get("line_snr"), t_open, t_close))
        prior = next((o for o in old_rows if _collinear(o, s, cfg["merge_angle_deg"], 2 * cfg["merge_offset_px"])), None)
        if prior is not None:
            conn.execute(f"UPDATE streaks SET {', '.join(c + ' = ?' for c in carried)} WHERE id = ?",
                         [prior[c] for c in carried] + [cur.lastrowid])
            old_rows.remove(prior)
        half = (s.get("width_fwhm_px") or seeing_px) / 2 + cfg["mask_half_width_seeing"] * seeing_px
        on |= D.footprint(diff.shape, s, half)
    rows = conn.execute("SELECT id, x_image, y_image FROM candidates WHERE job_id = ?", (job["id"],)).fetchall()
    flags = []
    for r in rows:
        y, x = int(round(r["y_image"])) - 1, int(round(r["x_image"])) - 1
        inside = 0 <= y < on.shape[0] and 0 <= x < on.shape[1] and bool(on[y, x])
        flags.append((int(inside), r["id"]))
    conn.executemany("UPDATE candidates SET on_streak = ? WHERE id = ?", flags)
    conn.execute("UPDATE jobs SET streaks_checked_at = datetime('now') WHERE id = ?", (job["id"],))
    conn.commit()
    return {"streaks": len(streaks), "on_streak": sum(f for f, _ in flags),
            "sources": {k: sum(s["source"] == k for s in streaks) for k in ("ours", "both", "ztf_mask")}}
