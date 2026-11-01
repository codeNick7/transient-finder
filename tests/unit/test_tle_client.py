import time

import pytest
from astropy.time import Time
from skyfield.api import EarthSatellite, load, wgs84

from transient_finder.crossref.tle_client import (
    _angular_separation_arcmin, get_active_satellites, match_satellites, valid_element_sets,
)

ISS_TLE = (
    "1 25544U 98067A   24362.50000000  .00016717  00000-0  10270-3 0  9993",
    "2 25544  51.6400 208.9163 0006317  69.9862  25.2906 15.49560294123456",
)  # element-set epoch 2024-12-27 12:00 UTC
PALOMAR = (33.35619, -116.86464, 1675.18)


def _iss_position(obs_mjd):
    ts = load.timescale()
    sat = EarthSatellite(*ISS_TLE, "ISS (ZARYA)", ts)
    t = ts.from_astropy(Time(obs_mjd, format="mjd", scale="utc"))
    ra, dec, _ = (sat - wgs84.latlon(*PALOMAR[:2], elevation_m=PALOMAR[2])).at(t).radec()
    return sat, ra._degrees, dec.degrees


def test_stale_element_set_is_not_used_for_a_distant_epoch():
    # Review F3 (was a strict xfail until amendment T-f): a 20-month-old element set used to
    # "match" a candidate placed exactly where it predicts. It must now be skipped.
    obs_mjd = 61273.40  # 2026-08-21, ~602 days after the element-set epoch
    sat, ra, dec = _iss_position(obs_mjd)
    assert match_satellites(ra, dec, obs_mjd, [sat], 10.0, *PALOMAR, max_tle_age_days=3) == []
    assert valid_element_sets([sat], obs_mjd, 3) == []


def test_element_set_within_age_limit_still_matches_and_reports_its_epoch():
    obs_mjd = 60671.5 + 1.0  # one day after the 2024-12-27 12:00 element-set epoch
    sat, ra, dec = _iss_position(obs_mjd)
    matches = match_satellites(ra, dec, obs_mjd, [sat], 10.0, *PALOMAR, max_tle_age_days=3)
    assert [m["name"] for m in matches] == ["ISS (ZARYA)"]
    assert matches[0]["separation_arcmin"] < 0.01
    assert matches[0]["element_set_epoch_mjd"] == pytest.approx(60671.5, abs=1e-4)


# +/-0.001 d (86 s) around the 3-day limit: the element-set epoch round-trips through TT, so an
# exact 3.000 d case would be decided by float noise, not by the rule
@pytest.mark.parametrize("days_from_epoch, valid", [(2.999, True), (-2.999, True), (3.001, False), (-3.001, False)])
def test_element_set_age_boundary_both_directions(days_from_epoch, valid):
    sat, _, _ = _iss_position(60671.5)
    assert bool(valid_element_sets([sat], 60671.5 + days_from_epoch, 3)) is valid


def test_angular_separation_is_zero_for_identical_coords():
    # acos-based separation has known floating-point imprecision very near zero separation
    assert _angular_separation_arcmin(30.0, 10.0, 30.0, 10.0) < 0.01


def test_angular_separation_matches_known_value():
    # 1 degree apart along the celestial equator (dec=0) = 60 arcmin
    sep = _angular_separation_arcmin(0.0, 0.0, 1.0, 0.0)
    assert abs(sep - 60.0) < 0.01


def test_get_active_satellites_skips_fetch_when_cache_is_fresh(tmp_path, monkeypatch):
    cache_path = tmp_path / "tle_cache.txt"
    cache_path.write_text(
        "ISS (ZARYA)\n"
        "1 25544U 98067A   24362.50000000  .00016717  00000-0  10270-3 0  9993\n"
        "2 25544  51.6400 208.9163 0006317  69.9862  25.2906 15.49560294123456\n"
    )

    calls = []

    class FakeLoader:
        def __init__(self, directory):
            pass

        def tle_file(self, url, reload=False, filename=None):
            calls.append(reload)
            return []

    monkeypatch.setattr("transient_finder.crossref.tle_client.Loader", FakeLoader)

    get_active_satellites(cache_path, min_refresh_hours=2)
    assert calls == [False]  # fresh cache (just written) -> no reload


def test_get_active_satellites_forces_fetch_when_cache_is_stale(tmp_path, monkeypatch):
    cache_path = tmp_path / "tle_cache.txt"
    cache_path.write_text("stale")
    old_time = time.time() - 3 * 3600  # 3 hours ago
    import os
    os.utime(cache_path, (old_time, old_time))

    calls = []

    class FakeLoader:
        def __init__(self, directory):
            pass

        def tle_file(self, url, reload=False, filename=None):
            calls.append(reload)
            return []

    monkeypatch.setattr("transient_finder.crossref.tle_client.Loader", FakeLoader)

    get_active_satellites(cache_path, min_refresh_hours=2)
    assert calls == [True]  # stale (> 2h old) -> reload allowed


def test_get_active_satellites_forces_fetch_when_no_cache_exists(tmp_path, monkeypatch):
    cache_path = tmp_path / "does_not_exist.txt"

    calls = []

    class FakeLoader:
        def __init__(self, directory):
            pass

        def tle_file(self, url, reload=False, filename=None):
            calls.append(reload)
            return []

    monkeypatch.setattr("transient_finder.crossref.tle_client.Loader", FakeLoader)

    get_active_satellites(cache_path, min_refresh_hours=2)
    assert calls == [True]
