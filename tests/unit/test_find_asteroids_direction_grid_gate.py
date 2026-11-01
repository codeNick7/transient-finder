"""Pre-gate on SearchDirections' velocity grid (amendment A0.6). Real incident 2026-10-30: a test
asking for v<=5 deg/day, dt=2 d, dx=0.5" made SearchDirections.b try to build a 2.07e10-point
grid (hundreds of GB) INSIDE the old Hough gate, spiking the user's machine. These tests never
build a large grid: GuardedDirections fails loudly if .b is touched."""
import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from transient_finder.linking import find_asteroids_client
from transient_finder.linking.find_asteroids_client import (
    DIRECTION_GRID_BYTES_PER_POINT, estimate_direction_grid_gib,
)


class GuardedDirections(find_asteroids_client.SearchDirections):
    @property
    def b(self):
        raise AssertionError("SearchDirections.b was built — the pre-gate did not refuse first")


@pytest.mark.parametrize("v, dt, dx", [(0.05, 2.0, 1.44), (0.1, 2.0, 2.0), (0.0137, 1.3, 0.77)])
def test_grid_side_matches_the_librarys_own_arange(v, dt, dx):
    half = (v * u.deg / u.day * dt * u.day / (dx * u.arcsec)).to(u.dimensionless_unscaled).value
    n_library = len(np.arange(-half, half + 1, 1))  # exactly what SearchDirections.b does
    expected_gib = n_library**2 * DIRECTION_GRID_BYTES_PER_POINT / 1024**3
    assert estimate_direction_grid_gib(v * u.deg / u.day, dt * u.day, dx * u.arcsec) == pytest.approx(expected_gib)


def test_incident_parameters_are_estimated_in_the_hundreds_of_gib():
    gib = estimate_direction_grid_gib(5 * u.deg / u.day, 2 * u.day, 0.5 * u.arcsec)
    assert gib > 1000  # 144001^2 points * 128 B ~ 2.5 TiB


def test_oversized_grid_is_refused_before_b_is_built(monkeypatch):
    monkeypatch.setattr(find_asteroids_client, "SearchDirections", GuardedDirections)
    catalog = Table({"ra": [150.0, 150.01, 150.02], "dec": [10.0, 10.0, 10.0],
                     "time": [60000.0, 60001.0, 60002.0]})
    with pytest.raises(MemoryError, match="velocity-direction grid"):
        find_asteroids_client.link_tracklets(
            catalog, np.arange(3),
            velocity_range=(0 * u.deg / u.day, 5 * u.deg / u.day),
            angle_range=(0 * u.deg, 360 * u.deg),
            dx=0.5 * u.arcsec, num_results=1, max_ram_gb=2.0,
        )
