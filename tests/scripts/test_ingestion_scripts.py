"""seed_jobs.py + download_pending.py — real scripts, external services faked at the HTTP /
client-function boundary (no network)."""
import json

import astropy.units as u
import pytest
import yaml
from astropy.time import Time

from tests.scripts.conftest import insert_job, run_script
from transient_finder.ingestion import alerce_client, irsa_client
from transient_finder.timeline import TimelineViolation

START, END = "2021-01-13T00:00", "2021-01-14T00:00"


def _frame(mid_iso: str, ffd: str, exptime: float = 30.0) -> dict:
    """IRSA metadata row whose obsjd (~start of exposure) puts MID-exposure at mid_iso."""
    obsjd = (Time(mid_iso, scale="utc") - exptime / 2 * u.s).jd
    return {"obsdate": mid_iso.replace("T", " ")[:19] + "+00", "filtercode": "zr", "field": "494",
            "ccdid": "4", "qid": "4", "filefracday": ffd, "obsjd": f"{obsjd:.9f}",
            "exptime": f"{exptime:.3f}"}


FAKE_FRAMES = [_frame("2021-01-13T02:01:28.778", "20210113084178"),
               _frame("2021-01-13T02:04:56.420", "20210113086586")]


def _seed(monkeypatch, frames=None, start=START, end=END, campaign="c1", ra="328.0"):
    queried = []

    def fake_search(ra_, dec_, qstart, qend):
        queried.append((qstart, qend))
        return FAKE_FRAMES if frames is None else frames

    monkeypatch.setattr(irsa_client, "search_science_frames", fake_search)
    monkeypatch.setattr(alerce_client, "cone_search",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("alerce down")))
    run_script("seed_jobs.py", "--campaign", campaign, "--ra", ra, "--dec", "1.58",
               "--radius-arcsec", "300", "--start", start, "--end", end, monkeypatch=monkeypatch)
    return queried


def test_seed_jobs_inserts_frames_with_obsmjd_even_when_alerce_fails(temp_env, monkeypatch):
    _seed(monkeypatch)
    rows = temp_env["conn"].execute("SELECT * FROM jobs ORDER BY filefracday").fetchall()
    assert len(rows) == 2
    assert rows[0]["status"] == "pending"
    assert rows[0]["night"] == "2021-01-13"
    assert rows[0]["obsmjd"] == pytest.approx(float(FAKE_FRAMES[0]["obsjd"]) - 2400000.5)
    assert rows[0]["irsa_frame_url"] == irsa_client.frame_download_url(FAKE_FRAMES[0])
    assert rows[0]["patch_id"] == "c1"


def test_seed_jobs_rerun_is_idempotent_and_never_resets_progress(temp_env, monkeypatch):
    conn = temp_env["conn"]
    _seed(monkeypatch)
    before = {r["irsa_frame_url"]: r["id"] for r in conn.execute("SELECT id, irsa_frame_url FROM jobs")}
    conn.execute("UPDATE jobs SET status='downloaded', raw_fits_path='/x.fits'")
    conn.commit()

    _seed(monkeypatch)

    rows = conn.execute("SELECT id, irsa_frame_url, status, raw_fits_path FROM jobs").fetchall()
    assert len(rows) == 2
    for r in rows:  # same rows, untouched - a REPLACE-style upsert would reset them to 'pending'
        assert r["id"] == before[r["irsa_frame_url"]]
        assert r["status"] == "downloaded" and r["raw_fits_path"] == "/x.fits"


def test_seed_creates_campaign_with_window_region_and_links_jobs(temp_env, monkeypatch):
    conn = temp_env["conn"]
    _seed(monkeypatch)
    _seed(monkeypatch, frames=[], ra="329.0")  # second cone, same window -> appended
    c = conn.execute("SELECT * FROM campaigns WHERE name='c1'").fetchone()
    assert (c["start_utc"], c["end_utc"]) == ("2021-01-13T00:00:00.000", "2021-01-14T00:00:00.000")
    assert [cone["ra"] for cone in json.loads(c["region_json"])] == [328.0, 329.0]
    assert {r[0] for r in conn.execute("SELECT campaign_id FROM jobs")} == {c["id"]}


def test_seed_keeps_only_frames_whose_mid_exposure_is_inside_the_window(temp_env, monkeypatch):
    frames = [
        _frame("2021-01-12T23:59:59.000", "a_before_start"),   # 1 s before start -> out
        _frame("2021-01-13T00:00:01.000", "b_after_start"),    # 1 s after start  -> in
        _frame("2021-01-13T23:59:59.000", "c_before_end"),     # 1 s before end   -> in
        _frame("2021-01-14T00:00:01.000", "d_after_end"),      # 1 s after end    -> out
    ]
    queried = _seed(monkeypatch, frames=frames)
    kept = sorted(r[0] for r in temp_env["conn"].execute("SELECT filefracday FROM jobs"))
    assert kept == ["b_after_start", "c_before_end"]
    # the IRSA query starts early (obsdate ~ exposure START), so in-window mids aren't missed
    qstart, qend = queried[0]
    assert Time(qstart, scale="utc") < Time(START + ":00", scale="utc")
    assert Time(qend, scale="utc") == Time(END + ":00", scale="utc")


def test_seed_refuses_to_change_an_existing_campaign_window(temp_env, monkeypatch):
    _seed(monkeypatch)
    with pytest.raises(TimelineViolation, match="already has window"):
        _seed(monkeypatch, end="2021-01-15T00:00")


def test_seed_refuses_date_only_window(temp_env, monkeypatch):
    with pytest.raises(TimelineViolation, match="time of day is required"):
        _seed(monkeypatch, start="2021-01-13")


def test_download_success_and_failure_are_recorded_per_job(temp_env, monkeypatch):
    conn = temp_env["conn"]
    ok = insert_job(conn, status="pending", url="https://example.invalid/ok_sciimg.fits")
    bad = insert_job(conn, status="pending", obsmjd=60001.0,
                     url="https://example.invalid/bad_sciimg.fits")

    def fake_download(url, dest_path):
        if "bad" in url:
            raise OSError("connection reset")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(b"x")

    monkeypatch.setattr(irsa_client, "download_frame", fake_download)
    run_script("download_pending.py", monkeypatch=monkeypatch)

    ok_row = conn.execute("SELECT * FROM jobs WHERE id=?", (ok,)).fetchone()
    assert ok_row["status"] == "downloaded"
    assert ok_row["raw_fits_path"].startswith(str(temp_env["raw"]))
    assert ok_row["raw_fits_path"].endswith("ok_sciimg.fits")
    bad_row = conn.execute("SELECT * FROM jobs WHERE id=?", (bad,)).fetchone()
    assert bad_row["status"] == "download_error" and bad_row["attempts"] == 1  # retryable (A3.1)
    assert "connection reset" in bad_row["error"]


def test_download_refuses_before_any_download_when_disk_is_low(temp_env, monkeypatch):
    import yaml
    cfg = yaml.safe_load(temp_env["config_path"].read_text())
    cfg["storage"]["min_free_space_gb"] = 1e9
    temp_env["config_path"].write_text(yaml.safe_dump(cfg))
    job = insert_job(temp_env["conn"], status="pending")
    calls = []
    monkeypatch.setattr(irsa_client, "download_frame", lambda *a: calls.append(a))

    with pytest.raises(RuntimeError, match="below the configured minimum"):
        run_script("download_pending.py", monkeypatch=monkeypatch)

    assert calls == []
    assert temp_env["conn"].execute("SELECT status FROM jobs WHERE id=?", (job,)).fetchone()[0] == "pending"


class _FakeResp:
    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self): return self
    def __exit__(self, *a): return False
    def raise_for_status(self): pass
    def iter_content(self, chunk_size): yield self.body


def _real_frame_bytes(tmp_path) -> bytes:
    from tests.component.synthetic import make_star_field_frame
    hdu, _ = make_star_field_frame(mjd=60000.0, t_days=0, seed=3)
    p = tmp_path / "ok.fits"
    hdu.writeto(p)
    return p.read_bytes()


def test_http_200_html_body_is_not_accepted_as_a_frame(temp_env, monkeypatch):
    # Review B1 (was a strict xfail): an HTML error page used to be saved as .fits + 'downloaded'.
    job = insert_job(temp_env["conn"], status="pending", url="https://example.invalid/x_sciimg.fits")
    monkeypatch.setattr(irsa_client.requests, "get",
                        lambda *a, **k: _FakeResp(b"<html>Service temporarily unavailable</html>"))
    run_script("download_pending.py", monkeypatch=monkeypatch)
    row = temp_env["conn"].execute("SELECT status, error, attempts, raw_fits_path FROM jobs WHERE id=?", (job,)).fetchone()
    assert row["status"] == "download_error" and "not a readable FITS" in row["error"]
    assert row["attempts"] == 1 and row["raw_fits_path"] is None
    assert not list(temp_env["raw"].rglob("*.fits")) and not list(temp_env["raw"].rglob("*.part"))


def test_download_retries_are_bounded_then_failed(temp_env, monkeypatch):
    job = insert_job(temp_env["conn"], status="pending", url="https://example.invalid/y_sciimg.fits")
    monkeypatch.setattr(irsa_client.requests, "get", lambda *a, **k: _FakeResp(b"<html>nope</html>"))
    for _ in range(5):  # more runs than max_attempts (3)
        run_script("download_pending.py", monkeypatch=monkeypatch)
    row = temp_env["conn"].execute("SELECT status, attempts FROM jobs WHERE id=?", (job,)).fetchone()
    assert (row["status"], row["attempts"]) == ("download_failed", 3)


def test_retry_succeeds_once_the_service_returns_a_real_frame(temp_env, monkeypatch):
    job = insert_job(temp_env["conn"], status="pending", url="https://example.invalid/z_sciimg.fits")
    monkeypatch.setattr(irsa_client.requests, "get", lambda *a, **k: _FakeResp(b"<html>busy</html>"))
    run_script("download_pending.py", monkeypatch=monkeypatch)
    good = _real_frame_bytes(temp_env["tmp"])
    monkeypatch.setattr(irsa_client.requests, "get", lambda *a, **k: _FakeResp(good))
    run_script("download_pending.py", monkeypatch=monkeypatch)
    row = temp_env["conn"].execute("SELECT status, attempts, error FROM jobs WHERE id=?", (job,)).fetchone()
    assert (row["status"], row["attempts"], row["error"]) == ("downloaded", 2, None)


def test_processing_errors_are_never_redownloaded(temp_env, monkeypatch):
    job = insert_job(temp_env["conn"], status="error")
    calls = []
    monkeypatch.setattr(irsa_client, "download_frame", lambda *a: calls.append(a))
    run_script("download_pending.py", monkeypatch=monkeypatch)
    assert calls == []
    assert temp_env["conn"].execute("SELECT status FROM jobs WHERE id=?", (job,)).fetchone()[0] == "error"


def test_previously_accepted_invalid_file_is_replaced_not_skipped(temp_env, monkeypatch):
    dest = temp_env["tmp"] / "frame.fits"
    dest.write_text("<html>accepted before validation existed</html>")
    good = _real_frame_bytes(temp_env["tmp"])
    monkeypatch.setattr(irsa_client.requests, "get", lambda *a, **k: _FakeResp(good))
    irsa_client.download_frame("https://example.invalid/frame.fits", dest)
    assert dest.read_bytes() == good


def test_seed_applies_the_ztf_quality_policy_from_search_metadata(temp_env, monkeypatch):
    frames = []
    for name, infobits in [("fatal", "256"),             # bit 8: photometric calibration not possible
                           ("bit25", "33554432"),        # real job-22 value: astrometry-only (user decision)
                           ("bit26", "100663296"),       # real Phaethon 01-14 value: bits 25+26 (user: keep)
                           ("bit27", str(1 << 27)),      # a still-undocumented bit
                           ("clear", "0")]:
        f = _frame("2021-01-13T03:00:00.000", name); f.update(infobits=infobits, seeing="2.0", maglimit="20.5")
        frames.append(f)
    _seed(monkeypatch, frames=frames)
    rows = {r["filefracday"]: r for r in temp_env["conn"].execute("SELECT * FROM jobs")}
    assert rows["fatal"]["status"] == "rejected_quality" and "[8]" in rows["fatal"]["error"]
    assert rows["bit27"]["status"] == "rejected_quality" and "undocumented bit(s) [27]" in rows["bit27"]["error"]
    assert rows["bit25"]["status"] == "pending" and rows["clear"]["status"] == "pending"
    assert rows["bit26"]["status"] == "pending"


def test_seed_refuses_bit26_when_the_config_does_not_allow_it(temp_env, monkeypatch):
    config = dict(temp_env["config"]); config["quality"] = {**config["quality"], "allow_bit26_for_astrometry": False}
    temp_env["config_path"].write_text(yaml.safe_dump(config))
    f = _frame("2021-01-04T03:00:00.000", "bit26"); f.update(infobits="67108864", seeing="2.0", maglimit="20.5")
    _seed(monkeypatch, frames=[f], start="2021-01-04T00:00:00", end="2021-01-05T00:00:00")
    row = temp_env["conn"].execute("SELECT status, error FROM jobs").fetchone()
    assert row["status"] == "rejected_quality" and "undocumented bit(s) [26]" in row["error"]


def test_within_narrows_the_query_but_not_the_campaign(temp_env, monkeypatch):
    frames = [_frame("2021-01-13T02:00:00.000", "night13"), _frame("2021-01-13T23:00:00.000", "late13")]
    queried = []

    def fake_search(ra_, dec_, qstart, qend):
        queried.append((qstart, qend))
        return frames

    monkeypatch.setattr(irsa_client, "search_science_frames", fake_search)
    monkeypatch.setattr(alerce_client, "cone_search", lambda *a, **k: [])
    run_script("seed_jobs.py", "--campaign", "c1", "--ra", "1", "--dec", "1", "--radius-arcsec", "300",
               "--start", START, "--end", END, "--within", "2021-01-13T01:00", "2021-01-13T04:00",
               monkeypatch=monkeypatch)
    kept = [r[0] for r in temp_env["conn"].execute("SELECT filefracday FROM jobs")]
    assert kept == ["night13"]                                   # late13 is outside --within
    assert Time(queried[0][1], scale="utc") == Time("2021-01-13T04:00:00", scale="utc")
    c = temp_env["conn"].execute("SELECT start_utc, end_utc FROM campaigns WHERE name='c1'").fetchone()
    assert tuple(c) == ("2021-01-13T00:00:00.000", "2021-01-14T00:00:00.000")  # campaign unchanged


def test_within_outside_the_campaign_window_is_refused(temp_env, monkeypatch):
    with pytest.raises(SystemExit):
        run_script("seed_jobs.py", "--campaign", "c1", "--ra", "1", "--dec", "1", "--radius-arcsec", "300",
                   "--start", START, "--end", END, "--within", "2021-01-12T23:00", "2021-01-13T04:00",
                   monkeypatch=monkeypatch)
