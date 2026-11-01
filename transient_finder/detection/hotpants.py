import subprocess
from pathlib import Path

import numpy as np

from transient_finder.config import REPO_ROOT

HOTPANTS_BINARY = REPO_ROOT / "tools" / "hotpants" / "hotpants"

# HOTPANTS has no NaN handling. Real incident (amendment A4, 2026-10-31): a reprojected IRSA
# reference with NaN edge strips + NaN-masked saturated pixels made HOTPANTS spin at 99% CPU for
# 8 h on one frame; with NaN set below the template lower-valid threshold it finished in 5.7 s.
# HOTPANTS treats template pixels below -tl as bad (documented default 0; passed explicitly) and
# writes bad output pixels as its fill value 1.0e-30.
# The invalid value must be only JUST below -tl: HOTPANTS still convolves an output pixel when
# >= 99% of the kernel weight lies on good pixels (-kfm 0.990), so up to 1% of the invalid value
# leaks in. Real incident (H1, 2026-10-31): -1e10 put |diff| ~ 1e8 into 88,505 "valid" pixels of
# job 43 and 246,382 of job 29 (272 / 666 garbage SExtractor sources with FWHM 0); -1.0 gives 0
# such pixels with identical real detections. Real template pixels are never < 0 (measured).
TEMPLATE_LOWER_VALID = 0.0
TEMPLATE_INVALID_VALUE = -1.0
DEFAULT_TIMEOUT_S = 300.0


def mask_invalid_template_pixels(template: np.ndarray) -> np.ndarray:
    """Replace NaN/inf template pixels with a value HOTPANTS masks as bad (< -tl)."""
    return np.where(np.isfinite(template), template, TEMPLATE_INVALID_VALUE).astype(np.float32)


def run_hotpants(
    science_path: Path,
    template_path: Path,
    diff_path: Path,
    *,
    science_gain: float,
    science_readnoise: float,
    science_saturate: float,
    template_gain: float,
    template_readnoise: float,
    template_saturate: float,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> None:
    """Difference science_path against template_path (must already share a WCS/pixel grid —
    HOTPANTS does PSF-matching convolution, not astrometric alignment) using the real per-frame
    gain/readnoise/saturation values from each image's own header. The template must already
    have invalid pixels masked (mask_invalid_template_pixels). Raises RuntimeError if HOTPANTS
    runs longer than timeout_s (it is killed) instead of hanging the batch."""
    if not HOTPANTS_BINARY.exists():
        raise RuntimeError(f"hotpants binary not found at {HOTPANTS_BINARY} — see tools/hotpants-build/README.md")

    diff_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(HOTPANTS_BINARY),
        "-inim", str(science_path),
        "-tmplim", str(template_path),
        "-outim", str(diff_path),
        "-ig", str(science_gain),
        "-ir", str(science_readnoise),
        "-iu", str(science_saturate),
        "-tg", str(template_gain),
        "-tr", str(template_readnoise),
        "-tu", str(template_saturate),
        "-tl", str(TEMPLATE_LOWER_VALID),
    ]
    try:
        subprocess.run(cmd, capture_output=True, check=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:  # subprocess.run kills the child before raising
        raise RuntimeError(f"hotpants exceeded {timeout_s:.0f} s on {science_path.name} and was killed") from exc

    if not diff_path.exists() or diff_path.stat().st_size == 0:
        raise RuntimeError(f"hotpants reported success but {diff_path} is missing/empty")


HOTPANTS_FILL_VALUE = np.float32(1.0e-30)  # HOTPANTS -fi default: invalid output pixels
MAX_DIFF_TO_SCIENCE_NOISE = 10.0
MAX_DIFF_MEDIAN_IN_SCIENCE_SIGMA = 5.0


def _robust_median_sigma(values: np.ndarray) -> tuple[float, float]:
    med = float(np.median(values))
    return med, float(1.4826 * np.median(np.abs(values - med)))


def check_difference_image(diff: np.ndarray, science: np.ndarray, max_abs: float | None = None) -> dict:
    """HOTPANTS can exit successfully yet write a garbage difference image when too much of the
    template is masked (amendment A4: 600x600 synthetic with 50% masked -> valid-pixel robust
    sigma 1.3e7 DN). A genuine difference image has noise of the order of the science image's own
    noise (real job 19: 4.1 vs ~11 DN). Raises RuntimeError if the valid pixels are far off that.
    max_abs (science + template saturation level): no genuine difference pixel can exceed it, and
    a robust sigma does not notice a few % of leaked garbage pixels (H1 incident, job 43)."""
    valid = (diff != HOTPANTS_FILL_VALUE) & np.isfinite(diff)
    if not valid.any():
        raise RuntimeError("difference image has no valid pixels")
    if max_abs is not None:
        n_impossible = int(np.sum(np.abs(diff[valid]) > max_abs))
        if n_impossible:
            raise RuntimeError(f"difference image failed sanity check: {n_impossible} valid pixel(s) "
                               f"beyond the physical bound |diff| <= {max_abs:g}")
    d_med, d_sig = _robust_median_sigma(diff[valid].astype(np.float64))
    _, s_sig = _robust_median_sigma(science[np.isfinite(science)].astype(np.float64))
    stats = {"valid_fraction": float(valid.mean()), "diff_median": d_med, "diff_sigma": d_sig,
             "science_sigma": s_sig}
    if d_sig > MAX_DIFF_TO_SCIENCE_NOISE * s_sig or abs(d_med) > MAX_DIFF_MEDIAN_IN_SCIENCE_SIGMA * s_sig:
        raise RuntimeError(f"difference image failed sanity check: {stats}")
    return stats
