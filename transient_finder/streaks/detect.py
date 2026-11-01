"""Satellite / aircraft / meteor streak detection (amendment section S2) on the DIFFERENCE image,
where static stars are already subtracted: PSF-matched smoothing -> threshold -> removal of compact
blobs -> probabilistic Hough line transform (scikit-image, fixed seed: reproducible) -> merging of
collinear segments -> per-streak width / brightness along the line. Complements ZTF's own
aircraft/satellite mask (bit 0), which real frames show to be incomplete (job 31: the faint upper
third of a frame-crossing streak is not masked)."""
import numpy as np
from scipy import ndimage
from skimage.transform import probabilistic_hough_line

HOTPANTS_FILL = np.float32(1e-30)
FWHM_PER_SIGMA = 2.3548200450309493


def robust_sigma(values: np.ndarray) -> float:
    med = np.median(values)
    return float(1.4826 * np.median(np.abs(values - med)))


def large_scale_background(image: np.ndarray, valid: np.ndarray, block_px: int) -> np.ndarray:
    """Median of block_px x block_px blocks (valid pixels only), smoothly upsampled. Real case
    (job 34): an unsubtracted scattered-light gradient in one corner of the difference image
    filled the threshold map and produced 68 false 'streaks'. A streak is a few px wide, so a
    32-px block median does not follow it."""
    ny, nx = image.shape
    by, bx = int(np.ceil(ny / block_px)), int(np.ceil(nx / block_px))
    pad = np.full((by * block_px, bx * block_px), np.nan, dtype=np.float32)
    pad[:ny, :nx] = np.where(valid, image, np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(pad.reshape(by, block_px, bx, block_px), axis=(1, 3))
    med = np.where(np.isfinite(med), med, np.nanmedian(med) if np.isfinite(med).any() else 0.0)
    med = ndimage.median_filter(med, size=3, mode="nearest")
    return ndimage.zoom(med, (ny / by, nx / bx), order=1)[:ny, :nx]


def binary_streak_map(diff: np.ndarray, seeing_px: float, cfg: dict) -> np.ndarray:
    """Pixels significantly above the smoothed noise, without compact blobs (point sources)."""
    valid = (diff != HOTPANTS_FILL) & np.isfinite(diff)
    clean = np.where(valid, diff, 0.0).astype(np.float32)
    if cfg.get("background_block_px"):
        clean = np.where(valid, clean - large_scale_background(clean, valid, int(cfg["background_block_px"])), 0.0).astype(np.float32)
    smooth = ndimage.gaussian_filter(clean, seeing_px / FWHM_PER_SIGMA)
    sig = robust_sigma(smooth[valid][:: max(1, int(valid.sum() // 2_000_000))])
    binary = (smooth > cfg["threshold_sigma"] * sig) & valid
    lab, n = ndimage.label(binary, structure=np.ones((3, 3)))
    if n:
        objs = ndimage.find_objects(lab)
        extent = np.array([max(s[0].stop - s[0].start, s[1].stop - s[1].start) for s in objs])
        keep = np.zeros(n + 1, dtype=bool)
        keep[1:] = extent >= cfg["min_blob_extent_px"]
        binary = keep[lab]
    return binary


def _fit_line(points: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted principal axis through points: (centre, unit direction)."""
    c = (points * weights[:, None]).sum(axis=0) / weights.sum()
    d = points - c
    cov = (d * weights[:, None]).T @ d
    w, v = np.linalg.eigh(cov)
    return c, v[:, np.argmax(w)]


def _merge(segments: list[tuple], cfg: dict) -> list[dict]:
    """Collinear Hough segments become one streak. Each streak's line is RE-FITTED through all its
    segments' endpoints as they join (length-weighted): anchoring on the first segment's own
    angle failed for long streaks, where the 0.5 deg Hough angle step alone puts the far end
    > 4 px off at 1,000 px (real probe: a 1,225 px injection found as 6 unmerged pieces). A
    segment joins if its angle agrees within merge_angle_deg and both its ends lie within
    merge_offset_px of the fitted line."""
    segs = []
    for (x0, y0), (x1, y1) in segments:
        p0, p1 = np.array([x0, y0], float), np.array([x1, y1], float)
        segs.append({"p0": p0, "p1": p1, "len": float(np.hypot(*(p1 - p0))),
                     "ang": float(np.degrees(np.arctan2(y1 - y0, x1 - x0)) % 180.0)})
    segs.sort(key=lambda s: -s["len"])
    streaks = []
    for s in segs:
        for st in streaks:
            ang = float(np.degrees(np.arctan2(st["u"][1], st["u"][0])) % 180.0)
            d = abs(ang - s["ang"]) % 180.0
            if min(d, 180.0 - d) > cfg["merge_angle_deg"]:
                continue
            n = np.array([-st["u"][1], st["u"][0]])
            if max(abs((s["p0"] - st["c"]) @ n), abs((s["p1"] - st["c"]) @ n)) > cfg["merge_offset_px"]:
                continue
            st["pts"] += [s["p0"], s["p1"]]
            st["w"] += [s["len"], s["len"]]
            st["c"], st["u"] = _fit_line(np.array(st["pts"]), np.array(st["w"]))
            st["n_segments"] += 1
            break
        else:
            u = (s["p1"] - s["p0"]) / s["len"]
            streaks.append({"pts": [s["p0"], s["p1"]], "w": [s["len"], s["len"]], "c": (s["p0"] + s["p1"]) / 2,
                            "u": u, "n_segments": 1})
    out = []
    for st in streaks:
        t = [(p - st["c"]) @ st["u"] for p in st["pts"]]
        a, b = st["c"] + st["u"] * min(t), st["c"] + st["u"] * max(t)
        out.append({"x0": float(a[0]) + 1, "y0": float(a[1]) + 1, "x1": float(b[0]) + 1, "y1": float(b[1]) + 1,  # FITS 1-indexed
                    "angle_deg": float(np.degrees(np.arctan2(st["u"][1], st["u"][0])) % 180.0),
                    "length_px": float(max(t) - min(t)), "n_segments": st["n_segments"]})
    return out


def profile(diff: np.ndarray, streak: dict, half_width_px: float, step_px: float = 2.0) -> dict:
    """Mean cross-streak profile along the streak: width (FWHM, px) from its second moment and
    mean peak surface brightness (DN/px), from pixels within half_width of the line."""
    p0 = np.array([streak["x0"] - 1, streak["y0"] - 1]); p1 = np.array([streak["x1"] - 1, streak["y1"] - 1])
    L = np.hypot(*(p1 - p0))
    u = (p1 - p0) / L
    n = np.array([-u[1], u[0]])
    offsets = np.arange(-half_width_px, half_width_px + 1.0)
    ts = np.arange(0.0, L, step_px)
    xs = p0[0] + np.outer(ts, np.ones_like(offsets)) * u[0] + np.outer(np.ones_like(ts), offsets) * n[0]
    ys = p0[1] + np.outer(ts, np.ones_like(offsets)) * u[1] + np.outer(np.ones_like(ts), offsets) * n[1]
    vals = ndimage.map_coordinates(np.where(np.isfinite(diff) & (diff != HOTPANTS_FILL), diff, np.nan).astype(float),
                                   [ys.ravel(), xs.ravel()], order=1, cval=np.nan).reshape(xs.shape)
    with np.errstate(all="ignore"):
        prof = np.nanmedian(vals, axis=0)
    prof = prof - np.nanmedian(np.r_[prof[:3], prof[-3:]])
    if not np.isfinite(prof).any():
        return {"width_fwhm_px": None, "peak_dn": None}
    # FWHM from the half-maximum crossings around the peak (interpolated). A second moment over
    # the window is dominated by noise in the wings (a 1 x seeing line measured 5 x seeing with a
    # +-30 px window - found by test_streaks), so it is not used.
    k = int(np.nanargmax(prof))
    peak = float(prof[k])
    if peak <= 0:
        return {"width_fwhm_px": None, "peak_dn": peak}
    half = peak / 2.0

    def crossing(step):
        i = k
        while 0 <= i + step < len(prof) and np.isfinite(prof[i + step]) and prof[i + step] > half:
            i += step
        j = i + step
        if not (0 <= j < len(prof)) or not np.isfinite(prof[j]):
            return None
        return offsets[i] + (offsets[j] - offsets[i]) * (prof[i] - half) / (prof[i] - prof[j])

    lo, hi = crossing(-1), crossing(+1)
    width = None if lo is None or hi is None else float(hi - lo)
    return {"width_fwhm_px": width, "peak_dn": peak}


def line_snr(diff: np.ndarray, streak: dict, half_width_px: float, pixel_sigma: float) -> float:
    """Significance of the streak: summed flux within half_width of the line over the noise of
    that many pixels (background ~0 in a difference image)."""
    fp = footprint(diff.shape, streak, half_width_px)
    v = diff[fp]
    v = v[np.isfinite(v) & (v != HOTPANTS_FILL)]
    return float(v.sum() / (pixel_sigma * np.sqrt(v.size))) if v.size else 0.0


def detect(diff: np.ndarray, seeing_px: float, cfg: dict) -> list[dict]:
    """Candidate streaks with length, angle, width, peak and line S/N. Acceptance cuts
    (min_line_snr, max_width_seeing) are applied here when set in cfg; None keeps everything
    (used by the S0 comparison to sweep them)."""
    binary = binary_streak_map(diff, seeing_px, cfg)
    if not binary.any():
        return []
    valid = (diff != HOTPANTS_FILL) & np.isfinite(diff)
    pixel_sigma = robust_sigma(diff[valid][:: max(1, int(valid.sum() // 2_000_000))])
    angles = np.radians(np.arange(-90.0, 90.0, cfg["angle_step_deg"]))
    segments = probabilistic_hough_line(binary, threshold=cfg["hough_threshold"], line_length=int(cfg["hough_min_segment_px"]),
                                        line_gap=int(cfg["line_gap_px"]), theta=angles, rng=cfg.get("seed", 0))
    streaks = [s for s in _merge(segments, cfg) if s["length_px"] >= cfg["min_length_px"]]
    out = []
    for s in streaks:
        s.update(profile(diff, s, cfg["profile_half_width_px"]))
        s["line_snr"] = line_snr(diff, s, seeing_px, pixel_sigma)
        s["width_seeing"] = None if s["width_fwhm_px"] is None else s["width_fwhm_px"] / seeing_px
        if cfg.get("min_line_snr") is not None and s["line_snr"] < cfg["min_line_snr"]:
            continue
        if cfg.get("max_width_seeing") is not None and (s["width_seeing"] is None or s["width_seeing"] > cfg["max_width_seeing"]):
            continue
        # detector rows/columns (bad columns, bleed trails): exactly axis-aligned lines are artifacts
        # (real: jobs 54/58, 2,700 px at 90.0 deg; acstools.satdet excludes multiples of 90 deg too)
        axis_tol = cfg.get("axis_aligned_tol_deg")
        if axis_tol is not None and min(s["angle_deg"] % 90.0, 90.0 - s["angle_deg"] % 90.0) <= axis_tol:
            continue
        out.append(s)
    return out


def footprint(shape: tuple[int, int], streak: dict, half_width_px: float) -> np.ndarray:
    """Boolean mask of pixels within half_width_px of the streak segment (FITS 1-indexed ends)."""
    p0 = np.array([streak["x0"] - 1, streak["y0"] - 1]); p1 = np.array([streak["x1"] - 1, streak["y1"] - 1])
    L = np.hypot(*(p1 - p0))
    u = (p1 - p0) / L
    r = half_width_px
    x_lo, x_hi = int(max(min(p0[0], p1[0]) - r - 1, 0)), int(min(max(p0[0], p1[0]) + r + 2, shape[1]))
    y_lo, y_hi = int(max(min(p0[1], p1[1]) - r - 1, 0)), int(min(max(p0[1], p1[1]) + r + 2, shape[0]))
    yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
    rel_x, rel_y = xx - p0[0], yy - p0[1]
    t = np.clip(rel_x * u[0] + rel_y * u[1], 0, L)
    d = np.hypot(rel_x - t * u[0], rel_y - t * u[1])
    mask = np.zeros(shape, dtype=bool)
    mask[y_lo:y_hi, x_lo:x_hi] = d <= r
    return mask
