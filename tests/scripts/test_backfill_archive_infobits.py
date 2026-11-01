from tests.scripts.conftest import insert_job, run_script
from transient_finder.ingestion import irsa_client


def test_backfill_matches_by_url_and_reports_missing(temp_env, monkeypatch):
    frame = {"filefracday": "20230225100000", "field": "1", "ccdid": "1", "qid": "1", "filtercode": "zr",
             "infobits": "33554432"}
    url = irsa_client.frame_download_url(frame)
    conn = temp_env["conn"]
    hit = insert_job(conn, url=url)
    miss = insert_job(conn, obsmjd=60001.0, url="https://example.invalid/not-in-irsa.fits")
    monkeypatch.setattr(irsa_client, "search_science_frames", lambda *a, **k: [frame])
    run_script("backfill_archive_infobits.py", "--campaign", "p1", monkeypatch=monkeypatch)
    got = dict(conn.execute("SELECT id, archive_infobits FROM jobs").fetchall())
    assert got[hit] == 33554432 and got[miss] is None
