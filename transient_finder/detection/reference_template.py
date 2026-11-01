from pathlib import Path

import numpy as np
from astropy.io import fits
from reproject import reproject_interp


def build_reference_template(reference_fits_paths: list[Path], target_header: fits.Header) -> np.ndarray:
    """Align each reference frame onto target_header's WCS/shape (reproject_interp, already
    verified in experiments/reproject_test/) and median-combine. Caller writes the result with
    target_header so the template shares the science frame's WCS, not the reverse."""
    if not reference_fits_paths:
        raise ValueError("need at least one reference frame to build a template")

    aligned = []
    for path in reference_fits_paths:
        data = fits.getdata(path)
        header = fits.getheader(path)
        reprojected, _footprint = reproject_interp((data, header), target_header)
        aligned.append(reprojected)

    stack = np.stack(aligned, axis=0)
    return np.nanmedian(stack, axis=0).astype(np.float32)
