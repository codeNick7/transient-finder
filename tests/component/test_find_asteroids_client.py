import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from transient_finder.linking import find_asteroids_client


def _synthetic_catalog():
    # Ports the exact synthetic scenario from experiments/find_asteroids_test/make_catalog.py,
    # already proven (2026-10-30) to recover v=0.05 deg/day, angle=30deg exactly.
    rng = np.random.default_rng(42)
    times = [0.0, 1.0, 2.0]
    v = 0.05
    angle = np.deg2rad(30)
    ra0, dec0 = 150.0, 10.0

    rows = []
    for t in times:
        ra = ra0 + v * t * np.cos(angle)
        dec = dec0 + v * t * np.sin(angle)
        rows.append((ra, dec, t))
    for t in times:
        for _ in range(40):
            ra = ra0 + rng.uniform(-0.02, 0.02)
            dec = dec0 + rng.uniform(-0.02, 0.02)
            rows.append((ra, dec, t))

    cat = Table()
    cat["ra"] = [r[0] for r in rows]
    cat["dec"] = [r[1] for r in rows]
    cat["time"] = [r[2] for r in rows]
    ids = np.arange(len(rows))
    return cat, ids


def test_link_tracklets_recovers_injected_object():
    catalog, ids = _synthetic_catalog()

    tracklets = find_asteroids_client.link_tracklets(
        catalog, ids,
        velocity_range=(0.045 * u.deg / u.day, 0.055 * u.deg / u.day),
        angle_range=(25 * u.deg, 35 * u.deg),
        dx=5.0 * u.arcsec,
        num_results=1,
        max_ram_gb=2.0,
    )

    assert len(tracklets) == 1
    t = tracklets[0]
    v = (t["vra"] ** 2 + t["vdec"] ** 2) ** 0.5
    angle_deg = np.degrees(np.arctan2(t["vdec"], t["vra"]))
    assert v == pytest.approx(0.05, abs=0.01)
    assert angle_deg == pytest.approx(30.0, abs=5.0)
    # the 3 real injected points (ids 0, 1, 2 by construction) should all be gathered
    assert set(t["candidate_ids"]) >= {0, 1, 2}


def test_link_tracklets_refuses_oversized_search_without_calling_search(monkeypatch):
    # Reproduces the real OOM-blowup parameters from docs/research (dx=1 arcsec, velocity
    # 0-0.1 deg/day, angle 0-60deg, over a ~1deg field -> 17,124 GiB) and asserts the pre-flight
    # gate raises BEFORE find_asteroids.search() is ever called — structural, not just a printed
    # number.
    rng = np.random.default_rng(1)
    n = 200
    catalog = Table()
    catalog["ra"] = rng.uniform(149.5, 150.5, n)
    catalog["dec"] = rng.uniform(9.5, 10.5, n)
    catalog["time"] = rng.uniform(0, 5, n)
    ids = np.arange(n)

    search_calls = []
    monkeypatch.setattr(
        find_asteroids_client, "search", lambda *a, **kw: search_calls.append(1)
    )

    with pytest.raises(MemoryError):
        find_asteroids_client.link_tracklets(
            catalog, ids,
            velocity_range=(0.0 * u.deg / u.day, 0.1 * u.deg / u.day),
            angle_range=(0 * u.deg, 60 * u.deg),
            dx=1.0 * u.arcsec,
            num_results=10,
            max_ram_gb=2.0,
        )

    assert search_calls == []
