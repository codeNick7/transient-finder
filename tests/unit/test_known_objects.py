"""Known-object ground truth (amendment A5.3), offline: a fake SkyBoT table with the REAL column
names/units (verified live 2026-10-31) through the real footprint / on-frame / magnitude logic."""
import sqlite3

import astropy.units as u
import pytest
from astropy.table import QTable

from tests.component.synthetic import make_star_field_frame
from transient_finder.crossref import known_objects


def _skybot_table(rows):
    t = QTable(rows=rows, names=("Number", "Name", "Type", "RA", "DEC", "V", "posunc", "RA_rate", "DEC_rate"),
               dtype=(str, str, str, float, float, float, float, float, float))
    t["RA"].unit, t["DEC"].unit, t["V"].unit = u.deg, u.deg, u.mag
    t["posunc"].unit, t["RA_rate"].unit, t["DEC_rate"].unit = u.arcsec, u.arcsec / u.h, u.arcsec / u.h
    return t


def test_only_objects_on_the_frame_and_bright_enough_are_kept_with_fits_pixels():
    hdu, _ = make_star_field_frame(mjd=60000.0, t_days=0.0, seed=1)
    centre, radius, wcs, shape = known_objects.frame_footprint(hdu.header)
    on_ra, on_dec = wcs.wcs_pix2world(119.0, 49.0, 0)  # 0-indexed pixel (119, 49) -> FITS (120, 50)
    table = _skybot_table([
        ("3200", "Phaethon", "NEA", float(on_ra), float(on_dec), 16.4, 0.05, 168.0, 69.2),
        ("0", "Faint", "MB>Inner", float(on_ra), float(on_dec), 21.5, 0.1, 50.0, 10.0),      # below limit
        ("0", "OffFrame", "MB>Inner", centre.ra.deg + 0.5, centre.dec.deg, 15.0, 0.1, 50.0, 10.0),
    ])
    objs = known_objects.objects_in_frame(table, wcs, shape, mag_limit=20.5)
    assert [o["name"] for o in objs] == ["Phaethon"]
    assert objs[0]["x_image"] == pytest.approx(120.0, abs=1e-6) and objs[0]["y_image"] == pytest.approx(50.0, abs=1e-6)
    assert (objs[0]["v_mag"], objs[0]["posunc_arcsec"], objs[0]["ra_rate_arcsec_h"]) == (16.4, 0.05, 168.0)
    assert radius == pytest.approx(centre.separation(wcs.pixel_to_world(0, 0)).deg)


def test_matching_reports_nearest_candidate_and_radius_decision():
    conn = sqlite3.connect(":memory:"); conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE k (id, name, ra, dec)"); conn.execute("CREATE TABLE c (id, ra, dec)")
    conn.executemany("INSERT INTO k VALUES (?,?,?,?)", [(1, "A", 10.0, 0.0), (2, "B", 10.1, 0.0)])
    conn.executemany("INSERT INTO c VALUES (?,?,?)", [(7, 10.0 + 2.0 / 3600, 0.0), (8, 10.1 + 5.0 / 3600, 0.0)])
    res = known_objects.match_known_objects(conn.execute("SELECT * FROM k").fetchall(),
                                            conn.execute("SELECT * FROM c").fetchall(), 3.0)
    assert [(r["candidate_id"], round(r["sep_arcsec"], 3), r["matched"]) for r in res] == [(7, 2.0, True), (8, 5.0, False)]


def test_no_candidates_means_every_known_object_is_missed():
    conn = sqlite3.connect(":memory:"); conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE k (id, name, ra, dec)"); conn.execute("INSERT INTO k VALUES (1, 'A', 1, 1)")
    (r,) = known_objects.match_known_objects(conn.execute("SELECT * FROM k").fetchall(), [], 3.0)
    assert (r["matched"], r["candidate_id"]) == (False, None)
