"""classify_candidates.py (real braai model), cross_reference.py (catalog clients faked at the
function boundary), backfill_obsmjd.py, check_ground_truth.py."""
import numpy as np
import pytest
from astropy.io import fits

from tests.component.synthetic import inject_gaussian
from tests.scripts.conftest import insert_job, run_script
from transient_finder.crossref import gaia_client, skybot_client, tle_client


MID = 60000.0 + 16.0 / 86400  # mid-exposure of a frame with OBSMJD 60000.0 (amendment V14)


def _insert_candidate(conn, job_id, *, ra=150.0, dec=10.0, mjd=60000.0, epoch=MID, x=50.0,
                      y=50.0, paths=(None, None, "unused")):
    cur = conn.execute(
        """INSERT INTO candidates (job_id, patch_id, night, filtercode, x_image, y_image, ra, dec,
               mag_auto, science_image_path, template_image_path, diff_image_path, obsmjd,
               epoch_mid_mjd)
           VALUES (?, 'p1', 'n', 'zr', ?, ?, ?, ?, 18.0, ?, ?, ?, ?, ?)""",
        (job_id, x, y, ra, dec, paths[0], paths[1], paths[2], mjd, epoch))
    conn.commit()
    return cur.lastrowid


# ---------------------------------------------------------------- classify_candidates.py

def test_classify_scores_every_eligible_candidate_once(temp_env, monkeypatch):
    conn, tmp = temp_env["conn"], temp_env["tmp"]
    rng = np.random.default_rng(0)
    paths = []
    for name in ("sci", "ref", "diff"):
        data = rng.normal(100.0, 5.0, (100, 100)).astype(np.float32)
        inject_gaussian(data, 49.0, 49.0, 3000.0, 2.0)
        p = tmp / f"{name}.fits"
        fits.writeto(p, data)
        paths.append(str(p))
    job = insert_job(conn, status="detected")
    eligible = [_insert_candidate(conn, job, x=50, y=50, paths=tuple(paths)),
                _insert_candidate(conn, job, x=10, y=90, paths=tuple(paths))]  # near edge: padded
    no_science = _insert_candidate(conn, job, paths=(None, None, paths[2]))

    run_script("classify_candidates.py", "--patch-id", "p1", "--filtercode", "zr", monkeypatch=monkeypatch)

    for cid in eligible:
        row = conn.execute("SELECT rb_score, rb_scored_at FROM candidates WHERE id=?", (cid,)).fetchone()
        assert row["rb_score"] is not None and 0.0 <= row["rb_score"] <= 1.0
        assert row["rb_scored_at"] is not None
    assert conn.execute("SELECT rb_score FROM candidates WHERE id=?", (no_science,)).fetchone()[0] is None

    first = conn.execute("SELECT id, rb_scored_at FROM candidates ORDER BY id").fetchall()
    conn.execute("UPDATE candidates SET rb_scored_at='sentinel' WHERE rb_score IS NOT NULL")
    conn.commit()
    run_script("classify_candidates.py", "--patch-id", "p1", "--filtercode", "zr", monkeypatch=monkeypatch)
    assert {r[0] for r in conn.execute("SELECT rb_scored_at FROM candidates WHERE rb_score IS NOT NULL")} == {"sentinel"}
    assert len(first) == 3


# ---------------------------------------------------------------- cross_reference.py

def _fake_catalogs(monkeypatch, *, skybot=None, gaia=None, tle=None, skybot_raises_for=(),
                   valid_sets=("sat",), calls=None):
    """Each argument maps candidate ra -> list of matches the fake client returns. Returns a
    list recording (catalog, epoch) for every lookup actually made. valid_sets=() simulates no
    satellite element set being valid at the candidate's epoch."""
    skybot, gaia, tle = skybot or {}, gaia or {}, tle or {}
    calls = calls if calls is not None else []

    def fake_skybot(ra, dec, epoch_mjd, radius_arcsec, obscode):
        calls.append(("skybot", epoch_mjd))
        if ra in skybot_raises_for:
            raise ConnectionError("SkyBoT unavailable")
        return skybot.get(ra, [])

    def fake_gaia(ra, dec, radius, epoch_mjd, max_pm):
        calls.append(("gaia", epoch_mjd))
        return gaia.get(ra, [])

    def fake_match(ra, dec, epoch_mjd, *a, **k):
        calls.append(("tle", epoch_mjd))
        return tle.get(ra, [])

    monkeypatch.setattr(skybot_client, "cone_search", fake_skybot)
    monkeypatch.setattr(gaia_client, "cone_search", fake_gaia)
    monkeypatch.setattr(tle_client, "get_active_satellites", lambda *a, **k: ["sat"])
    monkeypatch.setattr(tle_client, "valid_element_sets", lambda sats, epoch, age: list(valid_sets))
    monkeypatch.setattr(tle_client, "match_satellites", fake_match)
    return calls


def _xref(monkeypatch, *extra, catalogs="skybot,gaia,tle"):
    run_script("cross_reference.py", "--patch-id", "p1", "--filtercode", "zr",
               "--catalogs", catalogs, *extra, monkeypatch=monkeypatch)


@pytest.mark.parametrize("matches, expected", [
    ({"skybot": {150.0: [{"name": "A", "separation_arcsec": 2.0}]},
      "gaia": {150.0: [{"source_id": "1", "separation_arcsec": 1.0}]}}, "known_asteroid"),
    ({"skybot": {150.0: [{"name": "A", "separation_arcsec": 100.0}]},
      "tle": {150.0: [{"name": "SAT", "separation_arcmin": 1.0, "element_set_epoch_mjd": 60000.0}]}}, "known_asteroid_distant"),
    ({"tle": {150.0: [{"name": "SAT", "separation_arcmin": 1.0, "element_set_epoch_mjd": 60000.0}]},
      "gaia": {150.0: [{"source_id": "1", "separation_arcsec": 1.0}]}}, "known_satellite"),
    ({"gaia": {150.0: [{"source_id": "1", "separation_arcsec": 1.0}]}}, "known_star"),
    ({}, "unmatched"),
])
def test_match_status_priority(temp_env, monkeypatch, matches, expected):
    conn = temp_env["conn"]
    cid = _insert_candidate(conn, insert_job(conn, status="detected"))
    _fake_catalogs(monkeypatch, **matches)
    _xref(monkeypatch)
    row = conn.execute("SELECT * FROM candidates WHERE id=?", (cid,)).fetchone()
    assert row["match_status"] == expected
    assert row["crossref_checked_at"] is not None


def test_skybot_match_exactly_at_the_strict_radius_counts_as_known(temp_env, monkeypatch):
    conn = temp_env["conn"]
    cid = _insert_candidate(conn, insert_job(conn, status="detected"))
    strict = temp_env["config"]["cross_reference"]["skybot_match_radius_arcsec"]
    _fake_catalogs(monkeypatch, skybot={150.0: [{"name": "A", "separation_arcsec": float(strict)}]})
    _xref(monkeypatch)
    assert conn.execute("SELECT match_status FROM candidates WHERE id=?", (cid,)).fetchone()[0] == "known_asteroid"


def test_partial_catalog_run_preserves_earlier_results(temp_env, monkeypatch):
    conn = temp_env["conn"]
    cid = _insert_candidate(conn, insert_job(conn, status="detected"))
    _fake_catalogs(monkeypatch, skybot={150.0: [{"name": "2024 YR4", "separation_arcsec": 250.0}]})
    run_script("cross_reference.py", "--candidate-ids", str(cid), "--catalogs", "skybot",
               monkeypatch=monkeypatch)
    _fake_catalogs(monkeypatch)  # tle-only run finds nothing
    run_script("cross_reference.py", "--candidate-ids", str(cid), "--catalogs", "tle",
               monkeypatch=monkeypatch)
    row = conn.execute("SELECT * FROM candidates WHERE id=?", (cid,)).fetchone()
    assert row["skybot_match"] == "2024 YR4"
    assert row["skybot_sep_arcsec"] == 250.0
    assert row["match_status"] == "known_asteroid_distant"


def test_limit_and_already_checked_rows_are_respected(temp_env, monkeypatch):
    conn = temp_env["conn"]
    job = insert_job(conn, status="detected")
    ids = [_insert_candidate(conn, job, ra=150.0 + i * 0.01) for i in range(3)]
    _fake_catalogs(monkeypatch)
    _xref(monkeypatch, "--limit", "2")
    checked = [r[0] for r in conn.execute("SELECT id FROM candidates WHERE crossref_checked_at IS NOT NULL")]
    assert len(checked) == 2
    _xref(monkeypatch, "--limit", "2")
    assert conn.execute("SELECT COUNT(*) FROM candidates WHERE crossref_checked_at IS NOT NULL").fetchone()[0] == 3
    assert set(ids) == {r[0] for r in conn.execute("SELECT id FROM candidates")}


def test_nothing_is_checked_without_an_epoch_and_it_says_so(temp_env, monkeypatch):
    conn = temp_env["conn"]
    cid = _insert_candidate(conn, insert_job(conn, status="detected"), mjd=None, epoch=None)
    calls = _fake_catalogs(monkeypatch)
    _xref(monkeypatch)
    assert calls == []
    row = conn.execute("SELECT * FROM candidates WHERE id=?", (cid,)).fetchone()
    assert row["match_status"] == "not_checked_no_epoch"  # never claims "unmatched"
    assert row["crossref_epoch_mjd"] is None


def test_every_catalog_is_queried_at_mid_exposure_not_obsmjd(temp_env, monkeypatch):
    conn = temp_env["conn"]
    cid = _insert_candidate(conn, insert_job(conn, status="detected"))  # obsmjd 60000, epoch MID
    calls = _fake_catalogs(monkeypatch)
    _xref(monkeypatch)
    assert sorted(c for c, _ in calls) == ["gaia", "skybot", "tle"]
    assert all(epoch == MID for _, epoch in calls), calls
    row = conn.execute("SELECT crossref_epoch_mjd FROM candidates WHERE id=?", (cid,)).fetchone()
    assert row[0] == MID


def test_satellite_check_not_applicable_when_no_element_set_is_valid(temp_env, monkeypatch):
    conn = temp_env["conn"]
    cid = _insert_candidate(conn, insert_job(conn, status="detected"))
    calls = _fake_catalogs(monkeypatch, valid_sets=(),
                           tle={150.0: [{"name": "RAVAN", "separation_arcmin": 0.1,
                                         "element_set_epoch_mjd": 61340.0}]})
    _xref(monkeypatch)
    row = conn.execute("SELECT * FROM candidates WHERE id=?", (cid,)).fetchone()
    assert ("tle", MID) not in calls          # stale elements never propagated
    assert row["tle_check_status"] == "not_applicable"
    assert row["tle_match"] is None and row["tle_epoch_mjd"] is None
    assert row["match_status"] == "unmatched"  # asteroid/star checks did run and found nothing


def test_satellite_match_records_the_element_set_epoch(temp_env, monkeypatch):
    conn = temp_env["conn"]
    cid = _insert_candidate(conn, insert_job(conn, status="detected"))
    _fake_catalogs(monkeypatch, tle={150.0: [{"name": "SAT", "separation_arcmin": 2.0,
                                              "element_set_epoch_mjd": 59999.5}]})
    _xref(monkeypatch)
    row = conn.execute("SELECT * FROM candidates WHERE id=?", (cid,)).fetchone()
    assert (row["tle_match"], row["tle_check_status"], row["tle_epoch_mjd"]) == ("SAT", "checked", 59999.5)
    assert row["match_status"] == "known_satellite"


def test_recheck_with_no_result_clears_a_stale_match(temp_env, monkeypatch):
    conn = temp_env["conn"]
    cid = _insert_candidate(conn, insert_job(conn, status="detected"))
    _fake_catalogs(monkeypatch, skybot={150.0: [{"name": "A", "separation_arcsec": 2.0}]})
    run_script("cross_reference.py", "--candidate-ids", str(cid), "--catalogs", "skybot", monkeypatch=monkeypatch)
    _fake_catalogs(monkeypatch)
    run_script("cross_reference.py", "--candidate-ids", str(cid), "--catalogs", "skybot", monkeypatch=monkeypatch)
    row = conn.execute("SELECT * FROM candidates WHERE id=?", (cid,)).fetchone()
    assert row["skybot_match"] is None and row["match_status"] == "unmatched"


def test_one_failing_candidate_does_not_block_the_rest(temp_env, monkeypatch):
    # Review B4 (was a strict xfail until A7.3)
    conn = temp_env["conn"]
    job = insert_job(conn, status="detected")
    bad = _insert_candidate(conn, job, ra=150.0)
    good = _insert_candidate(conn, job, ra=150.5)
    _fake_catalogs(monkeypatch, skybot_raises_for=(150.0,))
    _xref(monkeypatch)
    assert conn.execute("SELECT crossref_checked_at FROM candidates WHERE id=?", (good,)).fetchone()[0] is not None
    b = conn.execute("SELECT match_status, match_detail, crossref_checked_at FROM candidates WHERE id=?", (bad,)).fetchone()
    assert b["match_status"] == "error" and "ConnectionError" in b["match_detail"] and b["crossref_checked_at"] is None


# ---------------------------------------------------------------- backfill_obsmjd.py

def test_backfill_reads_obsmjd_from_the_fits_header(temp_env, monkeypatch):
    conn, tmp = temp_env["conn"], temp_env["tmp"]
    p = tmp / "frame.fits"
    hdr = fits.Header()
    hdr["OBSMJD"] = 60671.4212731
    fits.writeto(p, np.zeros((4, 4), dtype=np.float32), header=hdr)
    job = insert_job(conn, raw_fits_path=str(p))
    conn.execute("UPDATE jobs SET obsmjd=NULL WHERE id=?", (job,))
    conn.commit()
    run_script("backfill_obsmjd.py", monkeypatch=monkeypatch)
    assert conn.execute("SELECT obsmjd FROM jobs WHERE id=?", (job,)).fetchone()[0] == pytest.approx(60671.4212731)


# ---------------------------------------------------------------- check_ground_truth.py

def test_check_ground_truth_reports_the_nearest_candidate(temp_env, monkeypatch, capsys):
    conn = temp_env["conn"]
    job = insert_job(conn, status="detected")
    conn.execute("UPDATE jobs SET night='2024-12-27' WHERE id=?", (job,))
    far = _insert_candidate(conn, job, ra=133.0, dec=0.5)
    near = _insert_candidate(conn, job, ra=132.984067 + 4.0 / 3600, dec=0.507861)  # 4" east
    conn.execute("UPDATE candidates SET night='2024-12-27'")
    conn.commit()
    run_script("check_ground_truth.py", "--patch-id", "p1", "--filtercode", "zr", "--night",
               "2024-12-27", "--ra", "132.984067", "--dec", "0.507861", "--radius-arcsec", "10",
               monkeypatch=monkeypatch)
    out = capsys.readouterr().out
    assert f"id={near}" in out and f"id={far}" not in out
    assert "separation=4.00\"" in out and "WITHIN" in out
    assert "position-only" in out


def test_check_ground_truth_moves_truth_to_the_candidate_epoch(temp_env, monkeypatch, capsys):
    # Real 2024 YR4 values (amendment V15): candidate 96696's real RA/Dec and frame OBSMJD from the
    # project DB, MPC shutter-open truth, SkyBoT rates; the frame's real SHUTOPEN/SHUTCLSD put
    # mid-exposure at OBSMJD + 1.042 s + 15.0015 s.
    conn = temp_env["conn"]
    job = insert_job(conn, status="detected")
    conn.execute("UPDATE jobs SET night='2024-12-27' WHERE id=?", (job,))
    obsmjd = 60671.42127310019
    mid = obsmjd + (1.042 + 15.0015) / 86400
    cid = _insert_candidate(conn, job, ra=132.9827868, dec=0.5082387, mjd=obsmjd, epoch=mid)
    conn.execute("UPDATE candidates SET night='2024-12-27'")
    conn.commit()
    run_script("check_ground_truth.py", "--patch-id", "p1", "--filtercode", "zr", "--night",
               "2024-12-27", "--ra", "132.984067", "--dec", "0.507861", "--radius-arcsec", "10",
               "--truth-mjd", "60671.421285", "--ra-rate", "-865.4", "--dec-rate", "697.3",
               monkeypatch=monkeypatch)
    out = capsys.readouterr().out
    assert f"id={cid}" in out and "epoch-corrected" in out
    sep = float(out.split("separation=")[1].split('"')[0])
    assert 1.5 < sep < 2.2, out  # 4.80" position-only -> ~1.8" on a common epoch
