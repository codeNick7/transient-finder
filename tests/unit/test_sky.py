"""Review B7: sky boxes across RA 0/360 and at high declination."""
import sqlite3

import numpy as np
import pytest

from transient_finder import sky
from transient_finder.linking import tiling


def _rows_in_box(points, ra, dec, r):
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE c (ra REAL, dec REAL)")
    conn.executemany("INSERT INTO c VALUES (?, ?)", points)
    where, params = sky.box_sql(ra, dec, r)
    return sorted(conn.execute(f"SELECT ra, dec FROM c WHERE {where}", params).fetchall())


def test_box_crosses_ra_zero():
    pts = [(359.999, 10.0), (0.001, 10.0), (180.0, 10.0)]
    assert _rows_in_box(pts, 0.0005, 10.0, 0.01) == [(0.001, 10.0), (359.999, 10.0)]


def test_box_widens_in_ra_with_declination():
    # 0.05 deg of RA at Dec 80 is only ~0.0087 deg on the sky: must be inside a 0.01 deg box
    assert _rows_in_box([(150.05, 80.0)], 150.0, 80.0, 0.01) == [(150.05, 80.0)]
    assert sky.ra_half_width_deg(80.0, 0.01) == pytest.approx(0.01 / np.cos(np.radians(80.0)), rel=1e-3)
    assert sky.ra_half_width_deg(89.995, 0.01) == 360.0


def test_tiles_step_by_cos_dec_and_wrap():
    tiles = tiling.tile_patch(359.99, 60.0, 600.0, 300.0)
    ras = [t["ra"] for t in tiles]
    assert all(0 <= r < 360 for r in ras) and min(ras) < 1.0 and max(ras) > 359.0
    steps = sorted({round((t["ra"] - 359.99 + 180) % 360 - 180, 6) for t in tiles if abs(t["dec"] - 60.0) < 1e-9})
    assert steps[1] - steps[0] == pytest.approx(600.0 / 3600 / np.cos(np.radians(60.0)), rel=1e-6)
