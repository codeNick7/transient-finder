import numpy as np
import pytest

from transient_finder.classification.cutouts import EDGE_PAD_VALUE, build_triplet, extract_cutout, l2_normalize


def test_extract_cutout_centered_well_within_bounds():
    data = np.zeros((200, 200), dtype=np.float32)
    data[99, 99] = 5.0  # 0-indexed pixel under FITS (x=100, y=100)
    cutout = extract_cutout(data, x=100, y=100, size=63)
    assert cutout.shape == (63, 63)
    assert cutout[31, 31] == 5.0  # center of a 63-size cutout is index 31


def test_extract_cutout_near_edge_is_padded_with_1e9_not_zero():
    data = np.ones((50, 50), dtype=np.float32) * 3.0
    cutout = extract_cutout(data, x=2, y=2, size=63)
    assert cutout.shape == (63, 63)
    # far corner of the cutout extends well past the 50x50 array -> must be the pad value
    assert cutout[0, 0] == EDGE_PAD_VALUE
    assert cutout[0, 0] != 0.0


def test_l2_normalize_matches_manual_computation():
    cutout = np.array([[3.0, 4.0]], dtype=np.float32)  # norm = 5
    normalized = l2_normalize(cutout)
    expected = cutout / 5.0
    np.testing.assert_allclose(normalized, expected, rtol=1e-5)


def test_l2_normalize_handles_all_zero_without_dividing_by_zero():
    cutout = np.zeros((5, 5), dtype=np.float32)
    normalized = l2_normalize(cutout)
    assert np.all(normalized == 0.0)
    assert not np.any(np.isnan(normalized))


def _distinct_channels():
    # Three spatially DIFFERENT patterns, so channel order is observable after normalization.
    # (The previous version used three constant images, which all normalize to the same value -
    # it passed with the channels reversed; replaced per review 2026-10-30.)
    yy, xx = np.indices((20, 20)).astype(np.float32)
    science = xx + 1.0          # gradient along x
    template = yy + 1.0         # gradient along y
    diff = np.ones((20, 20), dtype=np.float32)
    diff[9, 9] = 50.0           # point source at FITS (10, 10)
    return science, template, diff


def test_build_triplet_channel_order_is_science_template_diff():
    science, template, diff = _distinct_channels()
    triplet = build_triplet(science, template, diff, x=10, y=10, size=5)

    assert triplet.shape == (5, 5, 3)
    for channel, source in enumerate((science, template, diff)):
        expected = l2_normalize(extract_cutout(source, 10, 10, 5))
        np.testing.assert_allclose(triplet[..., channel], expected, rtol=1e-6)


def test_build_triplet_normalizes_each_channel_independently():
    science, template, diff = _distinct_channels()
    base = build_triplet(science, template, diff, x=10, y=10, size=5)
    scaled = build_triplet(science * 1000.0, template, diff, x=10, y=10, size=5)

    # scaling one input must not change the OTHER channels (it would under joint normalization)
    np.testing.assert_allclose(scaled[..., 1], base[..., 1], rtol=1e-6)
    np.testing.assert_allclose(scaled[..., 2], base[..., 2], rtol=1e-6)
    for channel in range(3):
        assert np.sqrt(np.sum(scaled[..., channel].astype(np.float64) ** 2)) == pytest.approx(1.0, rel=1e-5)
