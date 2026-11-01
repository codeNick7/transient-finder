"""Fake-source injection into REAL difference images (amendment H1.5) to set the filter thresholds
ZTF does not publish (sumrat, nneg, minimum FWHM/seeing, trail minor-axis width). Injection is
the standard way to measure what a filter does to genuine sources without using the truth objects
that H2 then measures with.

PSF: empirical, from the frame's own science image - median stack of isolated, unsaturated,
star-like SExtractor detections (FLAGS 0, CLASS_STAR >= 0.9, peak < 50% SATURATE), each shifted to
its sub-pixel centroid and normalised to unit sum. Trails = that PSF swept along a line.
"""
import numpy as np
from scipy.ndimage import shift as subpixel_shift

PSF_HALF = 12  # 25 x 25 px stamps (ZTF's PSF-fit cutout size, Explanatory Supplement §4 step 19e)


def empirical_psf(science: np.ndarray, stars: list[tuple[float, float]], half: int = PSF_HALF,
                  min_stars: int = 10) -> np.ndarray:
    """Median of background-subtracted, centroid-aligned, unit-sum star stamps. `stars` are FITS
    1-indexed (x, y). Raises ValueError with fewer than min_stars usable stamps."""
    stamps = []
    ny, nx = science.shape
    for x, y in stars:
        cx, cy = int(round(x)) - 1, int(round(y)) - 1
        if not (half + 2 <= cx < nx - half - 2 and half + 2 <= cy < ny - half - 2):
            continue
        s = science[cy - half:cy + half + 1, cx - half:cx + half + 1].astype(np.float64)
        if not np.isfinite(s).all():
            continue
        border = np.concatenate([s[0], s[-1], s[:, 0], s[:, -1]])
        s = s - np.median(border)
        total = s.sum()
        if total <= 0:
            continue
        yy, xx = np.indices(s.shape)
        core = s.clip(min=0)
        dy = (core * yy).sum() / core.sum() - half
        dx = (core * xx).sum() / core.sum() - half
        s = subpixel_shift(s, (-dy, -dx), order=3, mode="constant", cval=0.0)
        stamps.append(s / s.sum())
    if len(stamps) < min_stars:
        raise ValueError(f"only {len(stamps)} usable PSF stars (need {min_stars})")
    psf = np.median(np.array(stamps), axis=0)
    return psf / psf.sum()


def trail_kernel(psf: np.ndarray, length_px: float, angle_deg: float, steps_per_px: int = 4) -> np.ndarray:
    """The PSF swept uniformly along a line of length_px through the centre (a moving source's
    trail during the exposure), unit sum, on a stamp large enough to hold it."""
    half = psf.shape[0] // 2 + int(np.ceil(length_px / 2)) + 2
    out = np.zeros((2 * half + 1, 2 * half + 1))
    n = max(2, int(length_px * steps_per_px))
    ph = psf.shape[0] // 2
    # midpoint sampling: variance L^2 (1 - 1/n^2) / 12 = the segment's. (An endpoint-inclusive
    # linspace gives L^2 (n+1) / (12 (n-1)): trails ~4% too long at 6 px - found by test_trails.)
    for t in (np.arange(n) + 0.5) / n - 0.5:
        dx, dy = t * length_px * np.cos(np.radians(angle_deg)), t * length_px * np.sin(np.radians(angle_deg))
        placed = np.zeros_like(out)
        placed[half - ph:half + ph + 1, half - ph:half + ph + 1] = psf
        out += subpixel_shift(placed, (dy, dx), order=1, mode="constant", cval=0.0)
    return out / out.sum()


def flux_for_snr(snr: float, pixel_sigma: float, psf: np.ndarray) -> float:
    """Total flux giving the requested optimal (PSF-weighted) S/N in background-limited noise:
    S/N = F * sqrt(sum(P^2)) / sigma."""
    return float(snr * pixel_sigma / np.sqrt(np.sum(psf ** 2)))


def add_source(image: np.ndarray, kernel: np.ndarray, x: float, y: float, flux: float) -> None:
    """Add flux * kernel centred at FITS (x, y), with the sub-pixel offset, in place."""
    k = kernel.shape[0] // 2
    cx, cy = int(round(x)) - 1, int(round(y)) - 1
    frac = subpixel_shift(kernel, (y - 1 - cy, x - 1 - cx), order=3, mode="constant", cval=0.0)
    image[cy - k:cy + k + 1, cx - k:cx + k + 1] += (flux * frac).astype(image.dtype)


def radial_density_profile(star_xy: np.ndarray, cand_xy: np.ndarray, edges_px: np.ndarray,
                           usable: np.ndarray) -> np.ndarray:
    """Candidates per usable pixel in annuli around a set of stars (all stars stacked). `usable` is
    the boolean map of measurable pixels, so annuli cut by the frame edge or no-coverage regions
    are normalised by the area that could actually hold a detection."""
    counts, area = radial_counts(star_xy, cand_xy, edges_px, usable)
    with np.errstate(invalid="ignore", divide="ignore"):
        return counts / area


def radial_counts(star_xy: np.ndarray, cand_xy: np.ndarray, edges_px: np.ndarray,
                  usable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(candidate counts, usable-pixel area) per annulus, summed over stars - additive, so frames
    can be pooled before dividing."""
    from scipy.spatial import cKDTree
    counts = np.zeros(len(edges_px) - 1)
    area = np.zeros(len(edges_px) - 1)
    if len(star_xy) == 0:
        return counts, area
    tree = cKDTree(cand_xy) if len(cand_xy) else None
    r_max = edges_px[-1]
    yy, xx = np.mgrid[-int(r_max):int(r_max) + 1, -int(r_max):int(r_max) + 1]
    rr = np.hypot(xx, yy)
    ny, nx = usable.shape
    for sx, sy in star_xy:
        if tree is not None:
            idx = tree.query_ball_point([sx, sy], r_max)
            dist = np.hypot(cand_xy[idx, 0] - sx, cand_xy[idx, 1] - sy) if idx else np.array([])
            counts += np.histogram(dist, bins=edges_px)[0]
        cx, cy = int(round(sx)) - 1, int(round(sy)) - 1
        y0, y1 = max(cy - int(r_max), 0), min(cy + int(r_max) + 1, ny)
        x0, x1 = max(cx - int(r_max), 0), min(cx + int(r_max) + 1, nx)
        sub = usable[y0:y1, x0:x1]
        r = rr[y0 - (cy - int(r_max)):y1 - (cy - int(r_max)), x0 - (cx - int(r_max)):x1 - (cx - int(r_max))]
        area += np.histogram(r[sub], bins=edges_px)[0]
    return counts, area


def exclusion_radius(profile: np.ndarray, edges_px: np.ndarray, background: float, factor: float = 2.0,
                     area: np.ndarray | None = None, min_expected: float = 10.0) -> float:
    """Outer edge of the zone around a star where candidate density exceeds factor x background.
    Walking outward, the zone ends at the first CONCLUSIVE annulus back within factor x
    background; an annulus is conclusive only if its usable area would hold >= min_expected
    background candidates (with `area` given). Inconclusive annuli - e.g. a saturated core that is
    masked, so it has no usable pixels - never end the zone: nothing can be detected there."""
    radius = 0.0
    for k, (density, outer) in enumerate(zip(profile, edges_px[1:])):
        conclusive = np.isfinite(density) and (area is None or area[k] * background >= min_expected)
        if conclusive and density <= factor * background:
            break
        if not conclusive or density > factor * background:
            radius = float(outer)
    return radius


def threshold_report(values: np.ndarray, keep_fraction: float, side: str) -> float:
    """The cut that keeps keep_fraction of injected genuine sources: side 'min' -> lower
    percentile, 'max' -> upper percentile."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("no recovered injected sources")
    q = (1 - keep_fraction) * 100 if side == "min" else keep_fraction * 100
    return float(np.percentile(values, q))
