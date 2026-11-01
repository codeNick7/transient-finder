from tests.scripts.conftest import insert_job, run_script


def test_rejected_jobs_return_to_pending_or_downloaded_and_nothing_else_changes(temp_env, monkeypatch):
    conn = temp_env["conn"]
    on_disk = temp_env["tmp"] / "f.fits"; on_disk.write_text("x")
    a = insert_job(conn, status="rejected_quality", url="u1")
    b = insert_job(conn, status="rejected_quality", raw_fits_path=str(on_disk), url="u2")
    c = insert_job(conn, status="detected", url="u3")
    conn.execute("UPDATE jobs SET error='old reason' WHERE id IN (?, ?)", (a, b)); conn.commit()
    run_script("requeue_rejected.py", "--campaign", "p1", monkeypatch=monkeypatch)
    got = {r["id"]: (r["status"], r["error"]) for r in conn.execute("SELECT id, status, error FROM jobs")}
    assert got[a] == ("pending", None) and got[b] == ("downloaded", None) and got[c][0] == "detected"
