import astropy.units as u

from transient_finder.linking.find_asteroids_client import _normalize_angle_range


def test_full_circle_range_is_clamped_below_360():
    lo, hi = _normalize_angle_range((0 * u.deg, 360 * u.deg))
    assert (hi - lo) < 360 * u.deg
    assert (hi - lo) > 359 * u.deg


def test_sub_360_range_is_unchanged():
    lo, hi = _normalize_angle_range((10 * u.deg, 50 * u.deg))
    assert lo == 10 * u.deg
    assert hi == 50 * u.deg
