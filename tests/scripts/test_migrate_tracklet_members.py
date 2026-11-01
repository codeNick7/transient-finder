import json

import pytest

from tests.scripts.conftest import insert_job, run_script


def _cand(conn, job):
    return conn.execute("INSERT INTO candidates (job_id, patch_id, night, filtercode, diff_image_path) "
                        "VALUES (?, 'p1', 'n', 'zr', 'd')", (job,)).lastrowid


def _legacy_tracklet(conn, ids):
    return conn.execute("INSERT INTO tracklets (patch_id, filtercode, candidate_ids) VALUES ('p1','zr',?)",
                        (json.dumps(ids),)).lastrowid


def test_backfills_members_from_legacy_json_idempotently(temp_env, monkeypatch):
    conn = temp_env["conn"]
    job = insert_job(conn)
    a, b, c = (_cand(conn, job) for _ in range(3))
    t1, t2 = _legacy_tracklet(conn, [b, a]), _legacy_tracklet(conn, [c, c])  # duplicate id in JSON
    conn.commit()
    run_script("migrate_tracklet_members.py", monkeypatch=monkeypatch)
    run_script("migrate_tracklet_members.py", monkeypatch=monkeypatch)
    rows = sorted(tuple(r) for r in conn.execute("SELECT tracklet_id, candidate_id FROM tracklet_members"))
    assert rows == sorted([(t1, a), (t1, b), (t2, c)])


def test_refuses_and_changes_nothing_if_any_tracklet_is_dangling(temp_env, monkeypatch):
    conn = temp_env["conn"]
    job = insert_job(conn)
    a = _cand(conn, job)
    _legacy_tracklet(conn, [a])
    _legacy_tracklet(conn, [a, 999_999])  # risk #16: points at a deleted candidate
    conn.commit()
    with pytest.raises(SystemExit, match="REFUSED"):
        run_script("migrate_tracklet_members.py", monkeypatch=monkeypatch)
    assert conn.execute("SELECT COUNT(*) FROM tracklet_members").fetchone()[0] == 0
