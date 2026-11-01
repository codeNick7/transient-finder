"""Section S7: streak detection on synthetic difference images - recall by brightness, a YR4-like
asteroid trail is never a streak, a large-scale gradient and row/column artifacts give no
streaks, the footprint flags only candidates on the line, and ZTF bit-0 regions become segments."""
import numpy as np
import pytest
from scipy import ndimage

from transient_finder.streaks import detect as D
from transient_finder.streaks import run as R

CFG = {"min_length_px": 200, "hough_min_segment_px": 100, "background_block_px": 32, "threshold_sigma": 2.5,
       "min_blob_extent_px": 15, "angle_step_deg": 0.5, "hough_threshold": 10, "line_gap_px": 30, "merge_angle_deg": 2.0,
       "merge_offset_px": 10.0, "profile_half_width_px": 30, "seed": 0, "max_width_seeing": 4.0, "min_line_snr": None,
       "axis_aligned_tol_deg": 0.5, "mask_half_width_seeing": 2.0}
SEEING = 3.0
SHAPE = (800, 800)


def _noise(seed=0, sigma=10.0):
    # HOTPANTS-like spatially correlated noise
    n = np.random.default_rng(seed).normal(0, 1, SHAPE)
    n = ndimage.gaussian_filter(n, 0.8)
    return (n / n.std() * sigma).astype(np.float32)


def _line(img, x0, y0, x1, y1, peak, sigma=SEEING / 2.3548):
    p0, p1 = np.array([x0, y0], float), np.array([x1, y1], float)
    L = np.hypot(*(p1 - p0)); u = (p1 - p0) / L
    yy, xx = np.indices(img.shape)
    t = np.clip((xx - x0) * u[0] + (yy - y0) * u[1], 0, L)
    d = np.hypot(xx - x0 - t * u[0], yy - y0 - t * u[1])
    img += (peak * np.exp(-d ** 2 / (2 * sigma ** 2))).astype(img.dtype)


def _found(streaks, x0, y0, x1, y1):
    ang = np.degrees(np.arctan2(y1 - y0, x1 - x0)) % 180
    for s in streaks:
        d = abs(s["angle_deg"] - ang) % 180
        if min(d, 180 - d) < 2 and s["length_px"] > 0.5 * np.hypot(x1 - x0, y1 - y0):
            return True
    return False


@pytest.mark.parametrize("peak_sigma", [3.0, 5.0])
def test_bright_streak_is_detected_with_its_angle_and_length(peak_sigma):
    img = _noise(1)
    _line(img, 50, 120, 700, 610, peak_sigma * 10.0)
    st = D.detect(img, SEEING, CFG)
    assert _found(st, 50, 120, 700, 610)
    assert len(st) == 1 and st[0]["width_seeing"] < 2.0


def test_yr4_like_trail_is_never_a_streak():
    img = _noise(2)
    _line(img, 400, 400, 410, 395, 300.0)          # 10 px, very bright: an asteroid trail (H5)
    assert D.detect(img, SEEING, CFG) == []


def test_large_scale_gradient_and_axis_aligned_artifacts_give_no_streaks():
    img = _noise(3)
    yy, xx = np.indices(SHAPE)
    img += (60.0 * np.exp(-((xx - 800) ** 2 + (yy - 800) ** 2) / (2 * 250.0 ** 2))).astype(np.float32)   # job-34-like corner
    img[:, 300:302] += 80.0                                                                            # bad column
    assert D.detect(img, SEEING, CFG) == []
    assert len(D.detect(img, SEEING, {**CFG, "axis_aligned_tol_deg": None})) >= 1   # the column IS a line ...
    assert len(D.detect(img, SEEING, {**CFG, "background_block_px": None})) >= 1    # ... and the gradient fools it unremoved


def test_footprint_flags_pixels_near_the_segment_only():
    fp = D.footprint((100, 100), {"x0": 11.0, "y0": 51.0, "x1": 91.0, "y1": 51.0}, 3.0)
    assert fp[50, 50] and fp[53, 50] and not fp[54, 50] and not fp[50, 5]


def test_ztf_bit0_regions_become_segments_and_short_ones_are_dropped():
    mask = np.zeros((500, 500), dtype=np.int16)
    for t in range(0, 400):
        mask[100 + int(t * 0.5), 50 + t] |= 1
        mask[101 + int(t * 0.5), 50 + t] |= 1
    mask[400:403, 400:420] |= 1      # 20 px: not a streak
    mask[10:20, 10:20] |= 2          # another bit: ignored
    seg = R.ztf_mask_streaks(mask, 200)
    assert len(seg) == 1
    assert seg[0]["angle_deg"] == pytest.approx(np.degrees(np.arctan(0.5)), abs=0.5)
    assert seg[0]["length_px"] == pytest.approx(np.hypot(400, 200), rel=0.02)


def test_union_marks_ztf_regions_on_our_line_as_both():
    ours = [{"x0": 1.0, "y0": 1.0, "x1": 1001.0, "y1": 501.0, "angle_deg": float(np.degrees(np.arctan(0.5))), "length_px": 1118.0}]
    ztf = [{"x0": 201.0, "y0": 101.5, "x1": 601.0, "y1": 301.5, "angle_deg": float(np.degrees(np.arctan(0.5))), "length_px": 447.0,
            "source": "ztf_mask"},
           {"x0": 1.0, "y0": 400.0, "x1": 400.0, "y1": 400.0, "angle_deg": 0.0, "length_px": 399.0, "source": "ztf_mask"}]
    out = R.union(ours, ztf, CFG)
    assert sorted(s["source"] for s in out) == ["both", "ztf_mask"]


def test_broad_low_surface_brightness_band_is_not_a_streak():
    img = _noise(4)
    _line(img, 50, 100, 750, 500, 25.0, sigma=6 * SEEING / 2.3548)      # 6 x seeing wide
    assert D.detect(img, SEEING, CFG) == []
    assert len(D.detect(img, SEEING, {**CFG, "max_width_seeing": None})) >= 1


def test_merging_refits_the_line_so_long_streaks_are_not_split_by_the_hough_angle_step():
    th = np.radians(26.0)
    on = lambda t: (round(t * np.cos(th)), round(t * np.sin(th)))
    off = np.radians(26.5)                                              # first piece: 0.5 deg Hough step off
    a = ((0, 0), (round(600 * np.cos(off)), round(600 * np.sin(off))))
    c = (on(600), on(950))
    b = (on(1150), on(1500))         # 0.5 deg off the FIRST piece's line puts b > 10 px away; refit does not
    merged = D._merge([a, c, b], CFG)
    assert len(merged) == 1 and merged[0]["length_px"] > 1400


def test_bright_star_artifact_lines_are_recognised_from_the_ztf_mask():
    mask = np.zeros((400, 400), dtype=np.int16)
    mask[150:250, 198:203] |= 1 << 8          # saturated bleed column
    mask[195:205, 150:250] |= 1 << 12         # halo
    on_star = {"x0": 201.0, "y0": 140.0, "x1": 201.0, "y1": 260.0}
    crossing = {"x0": 10.0, "y0": 20.0, "x1": 390.0, "y1": 380.0}   # a satellite crossing the star briefly
    assert R.star_artifact_fraction(mask, on_star, 10) > 0.9
    assert R.star_artifact_fraction(mask, crossing, 10) < 0.15
