"""Trailed sources (amendment H5): a fast mover leaves a segment of length L during the exposure.
A uniform segment convolved with the PSF has second moments A^2 = L^2/12 + sigma^2 along it and
B^2 = sigma^2 across, so L = sqrt(12 (A^2 - B^2)) (real 2024 YR4, job 29: 9.34 px vs 9.96 px
between MPC's two trail-end positions; angle -30.1 vs -28.6 deg). Long trails are split into
fragments by SExtractor's deblending (injection: recovery 43% at 30-40 px), so fragments lying
on one line are merged. Pure functions: arrays in, trails out."""
import numpy as np

FWHM_PER_SIGMA = 2.3548200450309493


def trail_length(a_image: float, b_image: float) -> float:
    return float(np.sqrt(max(12.0 * (a_image ** 2 - b_image ** 2), 0.0)))


def _axis(theta_deg: float) -> np.ndarray:
    t = np.radians(theta_deg)
    return np.array([np.cos(t), np.sin(t)])


def merge_fragments(seeds: list[int], x: np.ndarray, y: np.ndarray, a: np.ndarray, b: np.ndarray,
                    theta: np.ndarray, elong: np.ndarray, seeing_px: float, cfg: dict) -> list[dict]:
    """Group detections on one line into trails. Seeds = indices of trail candidates (brightest
    first). A detection joins if it lies within the corridor (|offset across| <= corridor x
    seeing), within gap x seeing of the trail's current extent along the axis, and - if it is
    itself elongated - its axis agrees within max_angle_diff. Each detection joins one trail."""
    from scipy.spatial import cKDTree
    used = np.zeros(len(x), dtype=bool)
    trails = []
    xy = np.c_[x, y]
    half_len = np.array([trail_length(ai, bi) / 2 for ai, bi in zip(a, b)])
    tree = cKDTree(xy)
    for s in seeds:
        if used[s]:
            continue
        u = _axis(theta[s])
        n = np.array([-u[1], u[0]])
        near = np.array(tree.query_ball_point(xy[s], cfg["max_trail_px"]), dtype=int)
        dth = (theta[near] - theta[s]) % 180.0
        aligned = (np.minimum(dth, 180.0 - dth) <= cfg["max_angle_diff_deg"]) | (elong[near] <= cfg["round_elong"])
        rel = xy[near] - xy[s]
        along, across = rel @ u, rel @ n
        in_corridor = aligned & (np.abs(across) <= cfg["corridor_seeing"] * seeing_px)
        members = [s]
        lo, hi = -half_len[s], half_len[s]
        changed = True
        while changed:
            changed = False
            gap = cfg["gap_seeing"] * seeing_px
            ok = in_corridor & ~used[near] & (along + half_len[near] >= lo - gap) & (along - half_len[near] <= hi + gap)
            for k_local in np.where(ok)[0]:
                k = int(near[k_local])
                if k in members:
                    continue
                members.append(k)
                lo, hi = min(lo, along[k_local] - half_len[k]), max(hi, along[k_local] + half_len[k])
                changed = True
        used[members] = True
        centre = xy[s] + u * (lo + hi) / 2
        # merged length: extent of the fragments, minus the PSF wings each fragment's half-length
        # already excludes; a single detection keeps its moment length
        length = (hi - lo) if len(members) > 1 else 2 * half_len[s]
        trails.append({"members": members, "x": float(centre[0]), "y": float(centre[1]),
                       "length_px": float(length), "theta_deg": float(theta[s]), "n_fragments": len(members)})
    return trails


def stadium_mask(shape: tuple[int, int], x: float, y: float, length_px: float, theta_deg: float,
                 radius_px: float) -> np.ndarray:
    """Pixels within radius_px of the trail segment (a 'stadium'/capsule aperture). x, y FITS
    1-indexed centre."""
    u = _axis(theta_deg)
    half = length_px / 2
    r = int(np.ceil(half + radius_px)) + 2
    cy, cx = int(round(y)) - 1, int(round(x)) - 1
    yy, xx = np.mgrid[max(cy - r, 0):min(cy + r + 1, shape[0]), max(cx - r, 0):min(cx + r + 1, shape[1])]
    px, py = xx - (x - 1), yy - (y - 1)
    t = np.clip(px * u[0] + py * u[1], -half, half)
    d = np.hypot(px - t * u[0], py - t * u[1])
    mask = np.zeros(shape, dtype=bool)
    mask[yy[d <= radius_px], xx[d <= radius_px]] = True
    return mask


def aperture_correction(psf: np.ndarray, radius_px: float, length_px: float = 0.0, theta_deg: float = 0.0) -> float:
    """Fraction of a trail's flux inside its stadium aperture: the unit-sum PSF swept along the
    trail, summed within radius_px of the segment. For a long trail this is close to the 1-D
    cross-profile fraction, NOT the 2-D circular one (using the circular fraction over-corrected
    a 1-FWHM aperture by 4.4% - found by test_trails)."""
    from transient_finder.filtering.calibration import trail_kernel
    k = psf / psf.sum() if length_px <= 0 else trail_kernel(psf, length_px, theta_deg)
    h = k.shape[0] // 2
    m = stadium_mask(k.shape, h + 1.0, h + 1.0, max(length_px, 0.0), theta_deg, radius_px)
    return float(k[m].sum() / k.sum())


def trail_flux(diff: np.ndarray, trail: dict, radius_px: float, ap_corr: float) -> tuple[float, int]:
    """Aperture-corrected flux in the stadium around the trail (background ~0 in a difference
    image), and the number of pixels used. Invalid pixels (NaN / HOTPANTS fill) are excluded."""
    m = stadium_mask(diff.shape, trail["x"], trail["y"], trail["length_px"], trail["theta_deg"], radius_px)
    vals = diff[m]
    good = np.isfinite(vals) & (vals != np.float32(1e-30))
    return float(vals[good].sum() / ap_corr), int(good.sum())


def sky_motion(wcs, trail: dict, exptime_s: float) -> dict:
    """Sky position angle (deg E of N, of the trail axis; +180 equally possible) and rate
    (arcsec/h) from the trail's two ends through the frame WCS."""
    u = _axis(trail["theta_deg"])
    e1 = np.array([trail["x"], trail["y"]]) - u * trail["length_px"] / 2 - 1   # 0-indexed for astropy
    e2 = np.array([trail["x"], trail["y"]]) + u * trail["length_px"] / 2 - 1
    p1, p2 = wcs.pixel_to_world(*e1), wcs.pixel_to_world(*e2)
    pa = float(p1.position_angle(p2).deg) % 180.0
    return {"pa_deg_mod180": pa, "length_arcsec": float(p1.separation(p2).arcsec),
            "rate_arcsec_h": float(p1.separation(p2).arcsec / exptime_s * 3600.0)}
