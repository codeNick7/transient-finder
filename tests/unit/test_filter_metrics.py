"""H1 metrics against hand-computed values and ZTF's own definitions (Explanatory Supplement §4
step 19, §10.3)."""
import numpy as np
import pytest

from transient_finder.filtering import metrics as M


def _gauss(shape=(41, 41), x0=20.0, y0=20.0, amp=1000.0, sigma=1.5):
    yy, xx = np.indices(shape)
    return amp * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma ** 2))


def test_stamp_uses_fits_one_indexed_positions():
    data = np.arange(100.0).reshape(10, 10)
    s = M.stamp(data, x=5.0, y=3.0)            # FITS (5, 3) = array [2, 4]
    assert s.shape == (5, 5) and s[2, 2] == data[2, 4]
    assert M.stamp(data, x=1.0, y=1.0).shape == (3, 3)   # clipped at the corner


def test_nneg_counts_negative_pixels():
    s = np.ones((5, 5)); s[0, :3] = -1.0; s[4, 4] = -0.001
    assert M.nneg(s) == 4


def test_sumrat_is_one_for_clean_signal_and_cancels_for_a_dipole():
    clean = _gauss()[18:23, 18:23]
    assert M.sumrat(clean) == pytest.approx(1.0)
    dipole = _gauss(x0=19.0) - _gauss(x0=21.0)      # misaligned star: equal +/- lobes
    assert abs(M.sumrat(dipole[18:23, 18:23])) < 0.05
    noise = np.random.default_rng(1).normal(0, 1, (5, 5))
    assert abs(M.sumrat(noise)) < 0.9


def test_sumrat_hand_computed_with_the_median_filter():
    s = np.zeros((5, 5)); s[2, 2] = 100.0          # single hot pixel: a 3x3 median removes it
    assert M.sumrat(s) == 0.0
    s = np.full((5, 5), 2.0); s[:, :2] = -1.0       # median filter keeps the step: cols 0-1 -1, 2-4 2
    f = np.full((5, 5), 2.0); f[:, :2] = -1.0
    assert M.sumrat(s) == pytest.approx(f.sum() / np.abs(f).sum())


def test_nbad_uses_ztf_contamination_bits_and_our_invalid_pixels():
    z = np.zeros((5, 5)); ones = np.ones((5, 5))
    mask = np.zeros((5, 5), dtype=np.int16)
    mask[0, 0] = 1 << 1      # SExtractor detection: NOT bad
    mask[0, 1] = 1 << 11     # PSF source position: NOT bad
    mask[0, 2] = 1 << 8      # saturated: bad
    mask[0, 3] = 1 << 12     # halo: bad
    mask[0, 4] = 1 << 0      # satellite track: bad
    assert M.nbad(mask, ones, z, ones) == 3
    template = ones.copy(); template[1, 1] = -1.0               # no reference coverage
    diff = z.copy(); diff[2, 2] = M.HOTPANTS_FILL_VALUE          # HOTPANTS-invalid output
    science = ones.copy(); science[3, 3] = np.nan
    assert M.nbad(None, template, diff, science) == 3
    assert M.nbad(mask, template, diff, science) == 6


def test_mask_or_and_null_when_mask_unavailable():
    m = np.zeros((5, 5), dtype=np.int16); m[1, 1] = 2; m[3, 3] = 1
    assert M.mask_or(m) == 3 and M.mask_or(None) is None


def test_invalid_distance_counts_from_unusable_pixels_and_image_edges():
    diff = np.zeros((50, 50), dtype=np.float32)
    diff[:, :10] = M.HOTPANTS_FILL_VALUE
    f = M.FrameData(diff=diff, science=np.ones_like(diff), template=np.ones_like(diff), mask=None,
                    cr_mask=None, seeing_px=2.0)
    assert f.invalid_distance[25, 10] == 1.0       # first usable column next to the invalid strip
    assert f.invalid_distance[25, 30] == 20.0      # 20 px from the strip, 20 px from the right edge
    assert f.invalid_distance[0, 30] == 1.0        # image edge


def test_candidate_metrics_uses_seeing_for_shape_ratios():
    diff = _gauss((60, 60), 30.0, 30.0).astype(np.float32)
    f = M.FrameData(diff=diff, science=np.ones_like(diff), template=np.ones_like(diff), mask=None,
                    cr_mask=np.zeros(diff.shape, dtype=bool), seeing_px=4.0)
    cand = {"x_image": 31.0, "y_image": 31.0, "flux_auto": 500.0, "fluxerr_auto": 50.0,
            "a_image": 3.0, "b_image": 1.5, "fwhm_image": 4.0}
    m = M.candidate_metrics(cand, f)
    assert m["snr"] == 10.0 and m["elong"] == 2.0 and m["fwhm_ratio"] == 1.0
    assert m["b_ratio"] == pytest.approx(1.5 / (4.0 / M.FWHM_PER_SIGMA))
    assert m["trail_len_ratio"] == pytest.approx(np.sqrt(12 * (3.0 ** 2 - 1.5 ** 2)) / 4.0)
    assert m["nneg"] == 0 and m["sumrat"] == pytest.approx(1.0) and m["n_cr"] == 0
    assert m["mask_or"] is None and m["mindedge"] == 30.0
