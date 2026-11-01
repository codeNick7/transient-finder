import sqlite3

import pytest
from digest2.observation import _update_magnitude

from transient_finder.scoring.digest2_client import build_observations


def _row(ra, dec, epoch_mid_mjd, mag_auto, filtercode="zr"):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE t (ra REAL, dec REAL, epoch_mid_mjd REAL, mag_auto REAL, filtercode TEXT)")
    conn.execute("INSERT INTO t VALUES (?, ?, ?, ?, ?)", (ra, dec, epoch_mid_mjd, mag_auto, filtercode))
    return conn.execute("SELECT * FROM t").fetchone()


def test_magnitude_is_corrected_to_v_band_for_its_ztf_filter():
    # Amendment A3.4 / V6: digest2 only corrects bands inside its own file parsers, so an
    # r-band 18.5 must reach the classifier as V = 18.5 + 0.23.
    row = _row(30.0, 10.0, 61273.5, 18.5)
    obs = build_observations([row], obscode="I41")
    assert obs[0].mag == pytest.approx(18.73)
    assert obs[0].band == "r"
    assert obs[0].ra == 30.0
    assert obs[0].dec == 10.0
    assert obs[0].mjd == 61273.5
    assert obs[0].obscode == "I41"


def test_sextractor_undefined_mag_sentinel_maps_to_digest2_sentinel():
    row = _row(30.0, 10.0, 61273.5, 99.0)
    obs = build_observations([row], obscode="I41")
    assert obs[0].mag == 0.0


def test_null_magnitude_maps_to_digest2_sentinel():
    row = _row(30.0, 10.0, 61273.5, None)
    obs = build_observations([row], obscode="I41")
    assert obs[0].mag == 0.0


def test_observations_are_sorted_ascending_by_time_regardless_of_input_order():
    # Real finding (Phase 4): digest2.classify_tracklet requires strictly ascending time order
    # and fails with a generic unhelpful error otherwise. SQL `WHERE id IN (...)` does not
    # guarantee row order, so build_observations must sort, not just pass rows through.
    rows = [
        _row(30.1, 10.1, 61275.0, 18.0),
        _row(30.0, 10.0, 61273.0, 18.0),
        _row(30.05, 10.05, 61274.0, 18.0),
    ]
    obs = build_observations(rows, obscode="I41")
    mjds = [o.mjd for o in obs]
    assert mjds == sorted(mjds)


@pytest.mark.parametrize("filtercode, band, correction", [("zg", "g", -0.28), ("zr", "r", 0.23), ("zi", "i", 0.39)])
def test_band_correction_per_ztf_filter(filtercode, band, correction):
    (obs,) = build_observations([_row(30.0, 10.0, 61273.5, 18.0, filtercode)], obscode="I41")
    assert (obs.band, obs.mag) == (band, pytest.approx(18.0 + correction))


def test_digest2_private_correction_table_is_what_we_rely_on():
    # Pins digest2's PRIVATE _update_magnitude for our bands - a digest2 upgrade changing these
    # values (or removing the function) must fail here, not silently shift every score.
    assert _update_magnitude("g", 18.0) == pytest.approx(17.72)
    assert _update_magnitude("r", 18.0) == pytest.approx(18.23)
    assert _update_magnitude("i", 18.0) == pytest.approx(18.39)


def test_missing_magnitude_stays_missing_after_band_correction():
    (obs,) = build_observations([_row(30.0, 10.0, 61273.5, 99.0, "zi")], obscode="I41")
    assert obs.mag == 0.0  # digest2's "no magnitude" sentinel, not 0.39


def test_unknown_filtercode_is_refused_not_guessed():
    with pytest.raises(ValueError, match="unknown ZTF filtercode"):
        build_observations([_row(30.0, 10.0, 61273.5, 18.0, "zz")], obscode="I41")


def test_unreliable_photometry_reaches_digest2_as_no_magnitude():
    # bit-25 frames are astrometry-only (user decision 2026-10-31)
    conn = sqlite3.connect(":memory:"); conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE t (ra, dec, epoch_mid_mjd, mag_auto, filtercode, photometry_unreliable)")
    conn.executemany("INSERT INTO t VALUES (?,?,?,?,?,?)", [(30.0, 10.0, 61273.5, 18.0, "zr", 1),
                                                           (30.1, 10.0, 61274.5, 18.0, "zr", 0)])
    obs = build_observations(conn.execute("SELECT * FROM t").fetchall(), obscode="I41")
    assert [o.mag for o in obs] == [0.0, pytest.approx(18.23)]
