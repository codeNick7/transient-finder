"""Per-candidate quality metrics (amendment H1), following ZTF's own definitions wherever they
exist (ZTF Explanatory Supplement, §4 step 19 and §9; mask bits §10.3). Every metric is computed
once and stored, so the filters (filters.py) are thresholds over stored values.

Pixel convention: candidate x/y are SExtractor X_IMAGE/Y_IMAGE (FITS 1-indexed); the array pixel
is [round(y) - 1, round(x) - 1].
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, median_filter

# ZTF §10.3: "uncontaminated" pixels have (mask AND 6141) == 0, i.e. none of bits
# 0 (aircraft/satellite), 2-10 (responsivity, noisy, ghosts, spike, saturated, dead, NaN), 12 (halo).
ZTF_MASK_CONTAMINATED = 6141
# hotpants.mask_invalid_template_pixels marks no-data reference pixels with a value below 0
# (real template pixels are never negative - measured); HOTPANTS writes 1e-30 where its output
# is invalid (its -fi default).
TEMPLATE_INVALID_BELOW = 0.0
HOTPANTS_FILL_VALUE = np.float32(1.0e-30)
STAMP_HALF = 2  # ZTF's 5 x 5 stamp
FWHM_PER_SIGMA = 2.3548200450309493


@dataclass
class FrameData:
    """Everything the metrics need from one frame. mask / cr_mask may be None (filter disabled
    or product unavailable): the metrics that need them are then stored as NULL, never 0."""
    diff: np.ndarray
    science: np.ndarray
    template: np.ndarray
    mask: np.ndarray | None
    cr_mask: np.ndarray | None
    seeing_px: float

    def __post_init__(self):
        # distance (px) from every pixel to the nearest unusable difference pixel or image edge:
        # ZTF's 'mindedge' generalised to the irregular coverage a reprojected reference leaves
        usable = (self.diff != HOTPANTS_FILL_VALUE) & np.isfinite(self.diff)
        padded = np.pad(usable, 1, constant_values=False)
        self.invalid_distance = distance_transform_edt(padded)[1:-1, 1:-1]


def stamp(data: np.ndarray, x: float, y: float, half: int = STAMP_HALF) -> np.ndarray:
    """(2*half+1)^2 stamp centred on the candidate; the part inside the array only (a candidate at
    the very edge gets a smaller stamp - the edge filter handles those)."""
    cy, cx = int(round(y)) - 1, int(round(x)) - 1
    return data[max(cy - half, 0):cy + half + 1, max(cx - half, 0):cx + half + 1]


def nneg(diff_stamp: np.ndarray) -> int:
    """ZTF nneg: number of negative pixels in the 5 x 5 difference-image stamp."""
    return int(np.sum(diff_stamp < 0))


def sumrat(diff_stamp: np.ndarray) -> float:
    """ZTF sumrat: sum(p) / sum(|p|) of the 3 x 3 median-filtered 5 x 5 stamp. ~0 +- 0.25 for
    noise, -> 1 for clean positive signal, cancels for dipole (misalignment) residuals."""
    if diff_stamp.size == 0:
        return 0.0
    filtered = median_filter(np.asarray(diff_stamp, dtype=np.float64), size=3, mode="nearest")
    denom = float(np.sum(np.abs(filtered)))
    return float(np.sum(filtered) / denom) if denom > 0 else 0.0


def nbad(mask_stamp: np.ndarray | None, template_stamp: np.ndarray, diff_stamp: np.ndarray,
         science_stamp: np.ndarray) -> int:
    """ZTF nbad (prior-tagged bad pixels in the 5 x 5 stamp: mask AND 6141), extended with the
    pixels our pipeline could not measure: no-data reference pixels, HOTPANTS-invalid output
    pixels and non-finite science pixels."""
    bad = ~(template_stamp >= TEMPLATE_INVALID_BELOW) | (diff_stamp == HOTPANTS_FILL_VALUE) \
        | ~np.isfinite(diff_stamp) | ~np.isfinite(science_stamp)
    if mask_stamp is not None:
        bad = bad | ((mask_stamp.astype(np.int64) & ZTF_MASK_CONTAMINATED) != 0)
    return int(np.sum(bad))


def mask_or(mask_stamp: np.ndarray | None) -> int | None:
    """All ZTF mask bits present anywhere in the stamp (for per-bit filters, e.g. bit 0 streaks)."""
    if mask_stamp is None:
        return None
    if mask_stamp.size == 0:
        return 0
    return int(np.bitwise_or.reduce(mask_stamp.astype(np.int64).ravel()))


def elongation(a_image: float, b_image: float) -> float:
    """ZTF elong = aimage / bimage."""
    return float(a_image / b_image) if b_image and b_image > 0 else float("inf")


def snr(flux: float, fluxerr: float) -> float:
    return float(flux / fluxerr) if fluxerr and fluxerr > 0 else 0.0


def candidate_metrics(cand: dict, frame: FrameData) -> dict:
    """All stored metrics for one candidate (keys = candidate_metrics columns, minus the
    bright-star ones, which come from a catalog match)."""
    x, y = cand["x_image"], cand["y_image"]
    d = stamp(frame.diff, x, y)
    m = None if frame.mask is None else stamp(frame.mask, x, y)
    cy = min(max(int(round(y)) - 1, 0), frame.diff.shape[0] - 1)
    cx = min(max(int(round(x)) - 1, 0), frame.diff.shape[1] - 1)
    seeing_sigma = frame.seeing_px / FWHM_PER_SIGMA
    return {
        "nbad": nbad(m, stamp(frame.template, x, y), d, stamp(frame.science, x, y)),
        "nneg": nneg(d),
        "sumrat": sumrat(d),
        "snr": snr(cand["flux_auto"], cand["fluxerr_auto"]),
        "elong": elongation(cand["a_image"], cand["b_image"]),
        "fwhm": float(cand["fwhm_image"]),
        "fwhm_ratio": float(cand["fwhm_image"]) / frame.seeing_px,
        "b_ratio": float(cand["b_image"]) / seeing_sigma,
        # moment length of a trail (H5: L = sqrt(12 (A^2 - B^2))) in units of the seeing FWHM
        "trail_len_ratio": float(np.sqrt(max(12.0 * (float(cand["a_image"]) ** 2 - float(cand["b_image"]) ** 2), 0.0))) / frame.seeing_px,
        "mindedge": float(frame.invalid_distance[cy, cx]),
        "mask_or": mask_or(m),
        # cosmic-ray pixels in the 3 x 3 core (the source peak), not the whole stamp
        "n_cr": None if frame.cr_mask is None else int(np.sum(stamp(frame.cr_mask, x, y, half=1))),
    }
