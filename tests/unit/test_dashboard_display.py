import numpy as np
import pytest

from dashboard.display import cutout_local_position, mark_position, normalize_for_display
from transient_finder.classification.cutouts import extract_cutout


def test_normalize_for_display_is_uint8_monotonic_with_black_floor():
    # Replaces a test whose assertions (0 <= uint8 <= 255) could never fail (review 2026-10-30).
    arr = np.linspace(0, 1000, 100).reshape(10, 10)
    result = normalize_for_display(arr)
    assert result.dtype == np.uint8
    assert result.shape == arr.shape
    assert result.min() == 0  # faint end clips to black
    flat = result.ravel().astype(int)
    assert np.all(np.diff(flat) >= 0), "brighter input rendered darker"
    assert flat[-1] > flat[0]


@pytest.mark.parametrize("center, point", [
    ((150.0, 150.0), (150.0, 150.0)),   # same point -> cutout centre
    ((150.0, 150.0), (120.0, 190.0)),   # mover elsewhere in the frame
    ((150.4, 149.6), (151.0, 148.0)),   # fractional centre (rounding convention)
    ((10.0, 12.0), (14.0, 5.0)),        # centre near the edge (padded cutout)
])
def test_cutout_local_position_lands_on_the_marked_pixel(center, point):
    data = np.zeros((300, 300), dtype=np.float32)
    px, py = point
    data[int(round(py)) - 1, int(round(px)) - 1] = 7.0  # FITS 1-indexed -> numpy 0-indexed

    size = 101
    cutout = extract_cutout(data, center[0], center[1], size=size)
    lx, ly = cutout_local_position(center[0], center[1], size, px, py)

    assert cutout[int(round(ly)), int(round(lx))] == 7.0


def test_mark_position_draws_red_circle_and_leaves_centre_untouched():
    gray = np.full((41, 41), 30, dtype=np.uint8)
    # asymmetric (x=15, y=25) so an x/y swap would draw the circle somewhere else
    img = np.asarray(mark_position(gray, 15, 25, radius=8))
    assert img.shape == (41, 41, 3)
    assert tuple(img[25, 23]) == (255, 0, 0)       # row y=25, col x+radius=23: on the circle
    assert tuple(img[25, 15]) == (30, 30, 30)      # centre stays the original gray
    assert tuple(img[15, 23]) == (30, 30, 30)      # where a swapped circle would be


def test_normalize_for_display_handles_constant_array_without_crashing():
    arr = np.full((10, 10), 5.0)
    result = normalize_for_display(arr)
    assert result.shape == (10, 10)
    assert result.dtype == np.uint8


def test_normalize_for_display_handles_nan_without_crashing():
    arr = np.full((10, 10), np.nan)
    result = normalize_for_display(arr)
    assert result.shape == (10, 10)
    assert not np.any(np.isnan(result.astype(float)))


def test_padding_pixels_do_not_wash_out_real_background():
    # Real bug found live (dashboard): a wide cutout extending past the real CCD edge is partly
    # EDGE_PAD_VALUE (1e-9) padding. Including those in the percentile calc drags the 1st
    # percentile to ~0, stretching real sky background up near white instead of dark gray.
    rng = np.random.default_rng(0)
    real_sky = rng.normal(150.0, 5.0, (200, 301))  # most of the cutout: real sky background
    padding = np.full((101, 301), 1e-9)  # ~1/3 of the cutout: out-of-frame padding
    arr = np.vstack([real_sky, padding])

    result = normalize_for_display(arr)

    # the real sky background should render as a dark/mid gray, not washed out near-white
    sky_region_mean = result[:200].astype(float).mean()
    assert sky_region_mean < 150, (
        f"real sky background rendered at {sky_region_mean:.1f}/255 - padding pixels are "
        "corrupting the percentile stretch and washing the image out"
    )
    # padding itself should render as black (correctly showing "no data"), not mid-gray
    assert result[200:].astype(float).mean() < 10


def test_background_renders_dark_not_washed_out_mid_gray():
    # Real finding (user-reported, confirmed by looking at the actual rendered image, not just
    # a summary stat): a plain percentile stretch puts background median near the MIDDLE of the
    # output range by construction, since background pixels dominate the percentile computation
    # — that's a washed-out field, not the standard dark-background/bright-star convention.
    rng = np.random.default_rng(1)
    background = rng.normal(150.0, 8.0, (300, 300))  # realistic sky noise
    arr = background.copy()
    arr[150, 150] = 50000.0  # one bright real star

    result = normalize_for_display(arr)

    background_mean = np.delete(result, (150 * 300 + 150)).astype(float).mean()
    assert background_mean < 60, (
        f"background rendered at {background_mean:.1f}/255 - should be dark, not mid-gray"
    )
    assert result[150, 150] == 255  # the bright star should clip to pure white
