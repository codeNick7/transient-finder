"""Cross-night linking (A6.4): the midpoint test is exact under constant acceleration (no
acceleration bound needed for the position check), wrong velocities and long gaps are refused,
and arcs chain nights greedily without branching."""
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
import astropy.units as u

from transient_finder.linking import cross_night as X

CFG = {"max_gap_days": 3.0, "n_sigma": 5.0, "floor_arcsec": 5.0, "max_accel_arcsec_h_per_day": 30.0}


def _track(t_day, ra0=150.0, dec0=20.0, pa_deg=60.0, v=180.0, accel=0.0, night=None, sigma_v=1.0):
    """Tracklet of an object moving along a great circle with speed v + accel*t (arcsec/h, t days)."""
    hours = t_day * 24.0
    dist = v * hours + 0.5 * (accel / 24.0) * hours ** 2          # accel in arcsec/h per day
    start = SkyCoord(ra0, dec0, unit="deg")
    p = start.directional_offset_by(pa_deg * u.deg, dist * u.arcsec)
    speed = v + accel * t_day
    # local direction of motion at p: the great circle from start through p
    ahead = start.directional_offset_by(pa_deg * u.deg, (dist + 1.0) * u.arcsec)
    pa = p.position_angle(ahead).rad
    return {"epoch_mid_mjd": 59224.0 + t_day, "ra": p.ra.deg, "dec": p.dec.deg, "vra": speed * np.sin(pa),
            "vdec": speed * np.cos(pa), "sigma_v": sigma_v, "night": night or f"n{t_day}"}


def test_constant_velocity_object_links_with_tiny_mismatch_and_no_velocity_change():
    r = X.link_pair(_track(0.0), _track(2.0), CFG)
    assert r is not None and r["mismatch_arcsec"] < 0.5 and r["dv_arcsec_h"] < 0.01


def test_constant_acceleration_cancels_in_the_midpoint_test():
    r = X.link_pair(_track(0.0, accel=20.0), _track(2.0, accel=20.0), CFG)
    assert r is not None and r["mismatch_arcsec"] < 0.5          # 8,640" of accelerated motion
    assert r["dv_arcsec_h"] == pytest.approx(40.0, rel=0.01)       # the speed change is measured


def test_different_object_or_wrong_velocity_or_long_gap_is_refused():
    assert X.link_pair(_track(0.0), _track(2.0, pa_deg=80.0), CFG) is None        # different direction
    assert X.link_pair(_track(0.0), _track(2.0, v=150.0), CFG) is None            # different speed
    assert X.link_pair(_track(0.0), _track(3.5), CFG) is None                     # gap > max_gap_days
    assert X.link_pair(_track(2.0), _track(0.0), CFG) is None                     # b must be later


def test_velocity_check_is_independent_of_the_rotating_ra_dec_basis_near_the_pole():
    a, b = _track(0.0, dec0=80.0, pa_deg=90.0), _track(1.0, dec0=80.0, pa_deg=90.0)
    # the RA/Dec components DO change: the basis rotates by ~dRA*sin(Dec) = 6.8 deg over the day ...
    assert np.hypot(a["vra"] - b["vra"], a["vdec"] - b["vdec"]) > 15
    r = X.link_pair(a, b, CFG)
    assert r is not None and r["dv_arcsec_h"] < 0.05  # ... the motion does not


def test_arcs_chain_nights_and_never_branch():
    obj = [_track(t, night=f"n{t}") for t in (0.0, 1.0, 2.0, 4.0)]
    other = [_track(t, pa_deg=200.0, ra0=151.0, night=f"n{t}") for t in (0.0, 1.0)]
    arcs = X.build_arcs(obj + other, CFG)
    assert sorted(arcs) == [[0, 1, 2, 3], [4, 5]]


def test_a_skip_link_never_steals_the_slots_of_the_intermediate_night():
    # real Phaethon case: 01-10 -> 01-13 out-scored 01-10 -> 01-12 and broke the chain at 01-12
    obj = [_track(t, night=f"n{t}") for t in (0.0, 2.0, 3.0)]
    obj[1]["dec"] += 4.0 / 3600      # middle night measured 4" off: its links score worse than the skip 0 -> 2
    assert X.build_arcs(obj, CFG) == [[0, 1, 2]]


def test_positions_agreeing_at_the_midpoint_do_not_hide_a_large_velocity_change():
    # b placed so the two midpoint predictions coincide, but its speed differs by 120"/h over 2 days
    # (> n_sigma*sigma + max_accel*dt = 7 + 60): only the velocity check can refuse it
    a = _track(0.0, v=180.0)
    b = _track(2.0, v=240.0)          # mean speed 240 along the same great circle ...
    b["vra"], b["vdec"] = b["vra"] * 300.0 / 240.0, b["vdec"] * 300.0 / 240.0   # ... but measured at 300"/h
    # with an unlimited position tolerance the position test passes, so a refusal is the velocity check's
    assert X.link_pair(a, b, {**CFG, "floor_arcsec": 1e6}) is None
    assert X.link_pair(a, _track(2.0, v=180.0), {**CFG, "floor_arcsec": 1e6}) is not None
