"""Gaia J2016.0 -> frame-epoch propagation (amendment T-g), offline. Live counterpart:
tests/live/test_gaia_client.py (real Barnard's star query)."""
import math

import pytest

from transient_finder.crossref.gaia_client import match_at_epoch, propagate_to_epoch, query_radius_arcsec

BARNARD = {"source_id": "4472832130942575872", "ra": 269.44850252544, "dec": 4.73942005111,
           "pmra": -801.551, "pmdec": 10362.394}
J2016_MJD = 57388.5
MJD_2024 = 60671.5


def test_propagation_moves_dec_by_pmdec_times_elapsed_years():
    (p,) = propagate_to_epoch([BARNARD], MJD_2024)
    years = (MJD_2024 - J2016_MJD) / 365.25
    assert (p["dec_epoch"] - BARNARD["dec"]) * 3.6e6 == pytest.approx(10362.394 * years, rel=1e-4)
    # pmra is pmra*cos(dec): the RA coordinate change is larger by 1/cos(dec)
    d_ra_mas = (p["ra_epoch"] - BARNARD["ra"]) * 3.6e6
    assert d_ra_mas * math.cos(math.radians(BARNARD["dec"])) == pytest.approx(-801.551 * years, rel=1e-4)
    assert p["pm_applied"] is True


def test_propagation_to_j2016_is_identity():
    (p,) = propagate_to_epoch([BARNARD], J2016_MJD)
    assert abs(p["dec_epoch"] - BARNARD["dec"]) * 3.6e6 < 30  # < 0.03" (J2016.0 vs MJD 57388.5)


@pytest.mark.parametrize("pm", [None, float("nan")])
def test_star_without_proper_motion_keeps_catalog_position_and_is_flagged(pm):
    row = {**BARNARD, "pmra": pm, "pmdec": pm}
    (p,) = propagate_to_epoch([row], MJD_2024)
    assert (p["ra_epoch"], p["dec_epoch"], p["pm_applied"]) == (row["ra"], row["dec"], False)


def test_match_uses_epoch_position_not_catalog_position():
    (p,) = propagate_to_epoch([BARNARD], MJD_2024)
    at_epoch = match_at_epoch(p["ra_epoch"], p["dec_epoch"], 3.0, MJD_2024, [BARNARD])
    assert [m["source_id"] for m in at_epoch] == [BARNARD["source_id"]]
    assert at_epoch[0]["separation_arcsec"] < 0.01
    assert match_at_epoch(BARNARD["ra"], BARNARD["dec"], 3.0, MJD_2024, [BARNARD]) == []


def test_query_radius_covers_the_largest_possible_drift():
    years = (MJD_2024 - J2016_MJD) / 365.25
    r = query_radius_arcsec(3.0, MJD_2024, 10.4)
    assert r == pytest.approx(3.0 + 10.4 * years + 1.0, rel=1e-4)
    assert r > 93.0 + 3.0  # Barnard's real 2016->2024 drift (~93") fits inside the query circle
    assert query_radius_arcsec(3.0, J2016_MJD, 10.4) == pytest.approx(4.0, abs=0.01)


def test_gaia_calls_run_with_a_socket_timeout_and_restore_the_default():
    """A Gaia query must never wait forever on a dead connection (4 h hang, 2026-11-01)."""
    import socket
    from transient_finder.crossref import gaia_client
    before = socket.getdefaulttimeout()
    with gaia_client.socket_timeout(gaia_client.GAIA_SOCKET_TIMEOUT_S):
        assert socket.getdefaulttimeout() == gaia_client.GAIA_SOCKET_TIMEOUT_S
    assert socket.getdefaulttimeout() == before
