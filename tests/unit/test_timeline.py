"""Timeline core (amendment section T) — dedicated boundary tests, user requirement 2026-10-30:
every data source must follow the campaign's D1:T1 -> D2:T2 window."""
import astropy.units as u
import pytest
from astropy.io import fits
from astropy.time import Time

from transient_finder.timeline import (
    TimelineViolation, TimeWindow, element_set_is_valid, frame_epoch, metadata_epoch, parse_utc,
    reference_is_valid, require_in_window, shift_by_rate,
)

W = TimeWindow.from_iso("2021-01-04T00:00", "2021-01-18T00:00")


def t(iso):
    return Time(iso, scale="utc")


# ------------------------------------------------------------------ parse_utc

@pytest.mark.parametrize("text, expected", [
    ("2021-01-04T00:00", "2021-01-04T00:00:00.000"),
    ("2021-01-04 02:01:13", "2021-01-04T02:01:13.000"),
    ("2021-01-13 02:04:41.42+00", "2021-01-13T02:04:41.420"),   # IRSA obsdate style
    ("2021-01-13T02:04:41Z", "2021-01-13T02:04:41.000"),
    ("2021-01-13T02:04:41+00:00", "2021-01-13T02:04:41.000"),
])
def test_parse_utc_accepts_explicit_utc_date_times(text, expected):
    assert parse_utc(text).isot == expected


@pytest.mark.parametrize("text, message", [
    ("2021-01-04", "time of day is required"),
    ("2021-01-04T00:00+05:30", "only UTC"),
    ("2021-01-04T00:00-07:00", "only UTC"),
    ("yesterday at noon", "unparseable"),
])
def test_parse_utc_refuses_ambiguous_or_non_utc(text, message):
    with pytest.raises(TimelineViolation, match=message):
        parse_utc(text)


# ------------------------------------------------------------------ TimeWindow

@pytest.mark.parametrize("iso, inside", [
    ("2021-01-04T00:00:00.000", True),    # exactly start: inclusive
    ("2021-01-03T23:59:59.999", False),   # 1 ms before start
    ("2021-01-17T23:59:59.999", True),    # 1 ms before end
    ("2021-01-18T00:00:00.000", False),   # exactly end: exclusive
    ("2021-01-10T12:00:00.000", True),
])
def test_window_is_half_open(iso, inside):
    assert W.contains(t(iso)) is inside


def test_window_crossing_utc_midnight_and_year():
    w = TimeWindow.from_iso("2024-12-31T22:00", "2025-01-01T03:00")
    assert w.contains(t("2024-12-31T23:59:59")) and w.contains(t("2025-01-01T00:00:01"))
    assert not w.contains(t("2025-01-01T03:00:00"))


@pytest.mark.parametrize("start, end", [("2021-01-18T00:00", "2021-01-04T00:00"),
                                        ("2021-01-04T00:00", "2021-01-04T00:00")])
def test_window_must_have_start_before_end(start, end):
    with pytest.raises(TimelineViolation, match="not before end"):
        TimeWindow.from_iso(start, end)


def test_require_in_window_names_the_record():
    with pytest.raises(TimelineViolation, match="job 7 frame at 2021-01-18T00:00:00.000 is outside"):
        require_in_window(t("2021-01-18T00:00"), W, "job 7 frame")
    require_in_window(t("2021-01-04T00:00"), W, "job 8 frame")  # no raise


# ------------------------------------------------------------------ frame epoch

def _header(**cards):
    h = fits.Header()
    for k, v in cards.items():
        h[k] = v
    return h


def test_frame_epoch_from_real_ztf_shutter_times():
    # Real header values of the 2024 YR4 frame (job 29): mid = 10:06:54.0435
    h = _header(OBSMJD=60671.4212731, EXPTIME=30.0,
                SHUTOPEN="2024-12-27T10:06:39.042", SHUTCLSD="2024-12-27T10:07:09.045")
    epoch, source = frame_epoch(h)
    assert source == "SHUTOPEN/SHUTCLSD"
    assert abs((epoch - t("2024-12-27T10:06:54.0435")).to_value(u.ms)) < 0.01


def test_frame_epoch_falls_back_to_obsmjd_plus_half_exposure():
    epoch, source = frame_epoch(_header(OBSMJD=60671.4212731, EXPTIME=30.0))
    assert source == "OBSMJD+EXPTIME/2"
    assert abs((epoch - Time(60671.4212731, format="mjd", scale="utc")).to_value(u.s) - 15.0) < 1e-3


@pytest.mark.parametrize("cards, message", [
    ({}, "neither SHUTOPEN"),
    ({"OBSMJD": 60671.42}, "neither SHUTOPEN"),                       # no EXPTIME
    ({"SHUTOPEN": "2024-12-27T10:07:09", "SHUTCLSD": "2024-12-27T10:06:39"}, "not after"),
])
def test_frame_epoch_refuses_unusable_headers(cards, message):
    with pytest.raises(TimelineViolation, match=message):
        frame_epoch(_header(**cards))


def test_metadata_epoch_is_half_an_exposure_after_obsjd():
    e = metadata_epoch("2459227.586585600", "30.000")  # real IRSA row strings
    assert abs((e - Time(2459227.5865856, format="jd", scale="utc")).to_value(u.s) - 15.0) < 1e-3


# ------------------------------------------------------------------ reference rule (D7)

@pytest.mark.parametrize("ref_end, valid", [
    ("2018-11-10 00:00:00+00", True),            # real 494/4/4 reference (amendment V13)
    ("2021-08-25 00:00:00+00", False),           # real 1434/13/1 reference: after the window
    ("2021-01-03T23:59:59", True),               # 1 s before window start
    ("2021-01-04T00:00:00", False),              # exactly at start: overlaps the window
    ("2021-01-10T00:00:00", False),              # inside the window
])
def test_reference_must_be_built_entirely_before_the_window(ref_end, valid):
    assert reference_is_valid(parse_utc(ref_end), W) is valid


# ------------------------------------------------------------------ satellite element sets

@pytest.mark.parametrize("delta_days, valid", [(0.0, True), (2.999, True), (-2.999, True),
                                               (3.001, False), (-3.001, False), (602.0, False)])
def test_element_set_validity_is_symmetric_in_time(delta_days, valid):
    set_epoch = t("2024-12-27T12:00")
    assert element_set_is_valid(set_epoch, set_epoch + delta_days * u.day, 3.0) is valid


# ------------------------------------------------------------------ putting truth on a common epoch

def test_yr4_offset_shrinks_when_truth_is_moved_to_mid_exposure():
    # Real numbers (amendment V15): candidate 96696 vs MPC truth (shutter-open), SkyBoT rates.
    from astropy.coordinates import SkyCoord
    cand = SkyCoord(132.9827868, 0.5082387, unit="deg")
    truth = (132.984067, 0.507861)
    truth_t = Time(60671.421285, format="mjd", scale="utc")
    mid = t("2024-12-27T10:06:54.0435")

    before = cand.separation(SkyCoord(*truth, unit="deg")).arcsec
    ra, dec = shift_by_rate(*truth, -865.4, 697.3, truth_t, mid)
    after = cand.separation(SkyCoord(ra, dec, unit="deg")).arcsec
    assert before == pytest.approx(4.80, abs=0.01)
    assert 1.6 < after < 2.0


def test_shift_by_rate_moves_the_right_amount_in_each_axis():
    ra, dec = shift_by_rate(10.0, 60.0, 3600.0, 3600.0, t("2021-01-04T00:00"), t("2021-01-04T01:00"))
    assert dec == pytest.approx(61.0)              # 3600"/h for 1 h = 1 deg
    assert ra == pytest.approx(12.0)               # on-sky 1 deg at dec 60 = 2 deg of RA
