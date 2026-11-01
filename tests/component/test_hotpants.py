import numpy as np
import pytest
from astropy.io import fits

from tests.component.synthetic import make_reference_frame, make_star_field_frame
from transient_finder.detection.hotpants import (HOTPANTS_FILL_VALUE, check_difference_image,
                                                 mask_invalid_template_pixels, run_hotpants)


def test_run_hotpants_recovers_new_source_with_a_sane_difference_image(tmp_path):
    # Science = static star field + one new source; template = IRSA-style reference of the same
    # field without it (same WCS grid - HOTPANTS does PSF matching, not alignment). Earlier this
    # test used a star-less 200x200 frame and only checked the peak pixel; the difference image
    # itself was never checked (at 200x200 it is garbage outside the source - measured 2026-10-31).
    science_hdu, (ra, dec) = make_star_field_frame(mjd=60000.0, t_days=0.0, seed=11)
    template_hdu = make_reference_frame(end_jd=2458849.5)
    science_path, template_path, diff_path = tmp_path / "science.fits", tmp_path / "template.fits", tmp_path / "diff.fits"
    fits.writeto(science_path, science_hdu.data, header=science_hdu.header)
    fits.writeto(template_path, template_hdu.data, header=science_hdu.header)

    run_hotpants(
        science_path, template_path, diff_path,
        science_gain=5.0, science_readnoise=8.0, science_saturate=50000.0,
        template_gain=16 * 5.0 / 1.18, template_readnoise=8.0 * 4, template_saturate=60000.0,
    )

    diff = fits.getdata(diff_path)
    stats = check_difference_image(diff, science_hdu.data)
    assert stats["diff_sigma"] < 2 * stats["science_sigma"]
    peak_y, peak_x = np.unravel_index(np.nanargmax(diff), diff.shape)
    offset = ((peak_x - 130.0) ** 2 + (peak_y - 75.0) ** 2) ** 0.5  # make_star_field_frame mover start (t=0)
    assert offset < 4.0


def test_invalid_template_region_does_not_leak_into_valid_difference_pixels(tmp_path):
    # H1 incident (2026-10-31): the real job-43 reference has a no-coverage strip AND 1,630 small
    # invalid islands (mostly 2x2 px, NaN-masked saturated cores). Garbage diff pixels sat 2-12 px
    # from invalid pixels: HOTPANTS keeps an output pixel when >= 99% of the kernel weight is on
    # good pixels, so up to 1% of the fill value leaks in. It needs a BROAD kernel, i.e. a reference
    # sharper than the science frame (real: seeing 3.55" vs a sharper co-add); with equal PSFs the
    # kernel is ~a delta and nothing leaks (measured: 0 vs 3,215 leaked pixels at sigma 2.0 vs 1.2).
    science_hdu, _ = make_star_field_frame(mjd=60000.0, t_days=0.0, seed=11)
    template = make_reference_frame(end_jd=2458849.5, star_sigma=1.2).data.astype(np.float32)
    template[:, :37] = np.nan
    for y, x in [(60, 300), (200, 200), (250, 120), (330, 330), (150, 350)]:
        template[y:y + 2, x:x + 2] = np.nan
    science_path, template_path, diff_path = tmp_path / "s.fits", tmp_path / "t.fits", tmp_path / "d.fits"
    fits.writeto(science_path, science_hdu.data, header=science_hdu.header)
    fits.writeto(template_path, mask_invalid_template_pixels(template), header=science_hdu.header)
    run_hotpants(science_path, template_path, diff_path,
                 science_gain=5.0, science_readnoise=8.0, science_saturate=50000.0,
                 template_gain=16 * 5.0 / 1.18, template_readnoise=8.0 * 4, template_saturate=60000.0)
    diff = fits.getdata(diff_path)
    valid = diff != HOTPANTS_FILL_VALUE
    assert valid[:, :37].sum() == 0                                  # no-coverage strip is masked
    check_difference_image(diff, science_hdu.data, max_abs=50000.0 + 60000.0)
    assert np.abs(diff[valid]).max() < 50000.0


def test_physical_bound_catches_a_few_leaked_pixels_a_robust_sigma_misses():
    rng = np.random.default_rng(0)
    science = rng.normal(600.0, 11.0, (300, 300))
    diff = rng.normal(0.0, 4.0, (300, 300)).astype(np.float32)
    diff[100, 5:40] = 1.0e8                          # real job-43 magnitude, 0.04% of pixels
    check_difference_image(diff, science)            # the noise rules alone pass it ...
    with pytest.raises(RuntimeError, match="physical bound"):
        check_difference_image(diff, science, max_abs=110000.0)   # ... the bound does not
