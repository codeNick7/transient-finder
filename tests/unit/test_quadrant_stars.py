"""Per-quadrant Gaia cache (H1 / A7.1): one query per quadrant, re-query only when a frame is not
covered or needs fainter stars, positions propagated to the frame's own epoch (T3)."""
import sqlite3

import numpy as np
import pytest

from tests.component.synthetic import make_frame
from transient_finder import db
from transient_finder.crossref import quadrant_stars as Q


@pytest.fixture
def conn(tmp_path):
    c = db.get_connection(tmp_path / "t.db")
    db.init_schema(c)
    return c


JOB = {"id": 1, "field": 494, "ccdid": 4, "qid": 3}


def _header(ra0=150.0):
    return make_frame((400, 400), ra0, 10.0, [200, 200]).header


def _fake(calls, rows):
    def q(ra, dec, radius, g_max):
        calls.append((ra, dec, radius, g_max))
        return rows
    return q


STAR = {"source_id": "1", "ra": 150.0, "dec": 10.0, "pmra": 3600.0, "pmdec": 0.0, "g_mag": 9.0}  # 3.6"/yr


def test_one_query_per_quadrant_then_cached(conn):
    calls = []
    assert Q.ensure_quadrant_stars(conn, JOB, _header(), 21.0, query=_fake(calls, [STAR])) is True
    assert Q.ensure_quadrant_stars(conn, JOB, _header(), 21.0, query=_fake(calls, [STAR])) is False
    assert len(calls) == 1
    centre_radius = calls[0][2]
    half_diag = np.hypot(200, 200) * 0.0002778
    assert centre_radius == pytest.approx(half_diag + Q.FOOTPRINT_MARGIN_DEG, rel=0.01)


def test_requery_when_fainter_stars_or_an_uncovered_pointing_is_needed(conn):
    calls = []
    Q.ensure_quadrant_stars(conn, JOB, _header(), 18.0, query=_fake(calls, [STAR]))
    assert Q.ensure_quadrant_stars(conn, JOB, _header(), 21.0, query=_fake(calls, [STAR])) is True
    assert Q.ensure_quadrant_stars(conn, JOB, _header(ra0=150.3), 21.0, query=_fake(calls, [STAR])) is True
    assert calls[-1][2] > calls[0][2]   # widened to cover both pointings
    assert conn.execute("SELECT COUNT(*) FROM quadrant_stars").fetchone()[0] == 1   # replaced, not duplicated


def test_stars_are_propagated_to_the_frame_epoch(conn):
    Q.ensure_quadrant_stars(conn, JOB, _header(), 21.0, query=_fake([], [STAR, {**STAR, "source_id": "2", "g_mag": 17.0}]))
    j2026 = 61041.0  # ~2026.0, 10 years after J2016.0
    stars = Q.stars_at_epoch(conn, JOB, j2026, g_max=16.0)
    assert [s["source_id"] for s in stars] == ["1"]
    moved_arcsec = (stars[0]["ra_epoch"] - 150.0) * 3600 * np.cos(np.radians(10.0))
    assert moved_arcsec == pytest.approx(36.0, rel=0.01)


def test_nearest_dominant_star_picks_the_most_intrusive_zone():
    stars = [{"ra_epoch": 150.0, "dec_epoch": 10.0, "g_mag": 8.0},              # big zone, 50" away
             {"ra_epoch": 150.0, "dec_epoch": 10.0 + 45 / 3600, "g_mag": 14.0}]  # small zone, 5" away
    radius = lambda g: 60.0 if g <= 10 else 10.0
    cand_dec = np.array([10.0 + 50 / 3600, 10.5])
    g, sep = Q.nearest_dominant_star(np.array([150.0, 150.0]), cand_dec, stars, radius)
    assert g[0] == 8.0 and sep[0] == pytest.approx(50.0, abs=0.01)   # 60-50=10 beats 10-5=5
    assert g[1] == 8.0                                               # far from both: least negative
    g2, _ = Q.nearest_dominant_star(np.array([150.0]), np.array([10.0]), [], radius)
    assert np.isnan(g2[0])
