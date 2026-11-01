from transient_finder import db


def test_init_schema_creates_jobs_table(tmp_path):
    conn = db.get_connection(tmp_path / "test.db")
    db.init_schema(conn)
    tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    assert any(row["name"] == "jobs" for row in tables)


def test_insert_or_ignore_is_idempotent_on_frame_url(tmp_path):
    conn = db.get_connection(tmp_path / "test.db")
    db.init_schema(conn)

    row = (
        "patch-1", 30.0, 10.0, "2026-08-21", "zg", 503, 6, 3, "20260821469826",
        "https://example.com/frame.fits",
    )
    insert_sql = """
        INSERT OR IGNORE INTO jobs
            (patch_id, ra, dec, night, filtercode, field, ccdid, qid, filefracday,
             irsa_frame_url)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    cur1 = conn.execute(insert_sql, row)
    cur2 = conn.execute(insert_sql, row)
    conn.commit()

    assert cur1.rowcount == 1
    assert cur2.rowcount == 0
    count = conn.execute("SELECT COUNT(*) AS n FROM jobs").fetchone()["n"]
    assert count == 1


def test_wal_mode_is_enabled(tmp_path):
    conn = db.get_connection(tmp_path / "test.db")
    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert mode == "wal"


def test_init_schema_creates_tracklets_table(tmp_path):
    conn = db.get_connection(tmp_path / "test.db")
    db.init_schema(conn)
    tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    assert any(row["name"] == "tracklets" for row in tables)


def test_obsmjd_column_migration_is_idempotent(tmp_path):
    db_path = tmp_path / "test.db"
    conn = db.get_connection(db_path)
    db.init_schema(conn)
    conn.close()

    # Re-opening and re-running init_schema on an existing db must not raise
    # "duplicate column name" — this is the real scenario for the already-populated
    # jobs/candidates tables from Phase 1/2.
    conn2 = db.get_connection(db_path)
    db.init_schema(conn2)

    columns = {row["name"] for row in conn2.execute("PRAGMA table_info(jobs)")}
    assert "obsmjd" in columns
    columns = {row["name"] for row in conn2.execute("PRAGMA table_info(candidates)")}
    assert "obsmjd" in columns


def test_foreign_keys_are_enforced_on_every_connection(tmp_path):
    # SQLite ignores REFERENCES clauses unless PRAGMA foreign_keys=ON per connection (A1.3).
    import sqlite3

    import pytest
    conn = db.get_connection(tmp_path / "test.db")
    db.init_schema(conn)
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        conn.execute("INSERT INTO candidates (job_id, patch_id, night, filtercode, diff_image_path) "
                     "VALUES (12345, 'p', 'n', 'zr', 'd')")


def test_deleting_a_tracklet_cascades_to_its_members(tmp_path):
    conn = db.get_connection(tmp_path / "test.db")
    db.init_schema(conn)
    job = conn.execute("INSERT INTO jobs (patch_id, ra, dec, night, filtercode, field, ccdid, qid, "
                       "filefracday, irsa_frame_url) VALUES ('p',0,0,'n','zr',1,1,1,'f','u')").lastrowid
    cand = conn.execute("INSERT INTO candidates (job_id, patch_id, night, filtercode, diff_image_path) "
                        "VALUES (?, 'p', 'n', 'zr', 'd')", (job,)).lastrowid
    tid = conn.execute("INSERT INTO tracklets (patch_id, filtercode, candidate_ids) VALUES ('p','zr','[]')").lastrowid
    db.add_tracklet_members(conn, tid, [cand])
    conn.execute("INSERT INTO tracklet_scores (tracklet_id) VALUES (?)", (tid,))
    db.delete_tracklets(conn, [tid])
    assert conn.execute("SELECT COUNT(*) FROM tracklet_members").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM tracklet_scores").fetchone()[0] == 0
    conn.execute("DELETE FROM candidates WHERE id = ?", (cand,))  # now free to delete


def test_ensure_mask_leaves_no_write_transaction_open(tmp_path):
    """The filter stage runs L.A.Cosmic and Gaia queries after ensure_mask: a write transaction
    left open across them locked out every other writer (measured 2026-11-01)."""
    from transient_finder.filtering import run as frun
    conn = db.get_connection(tmp_path / "t.db"); db.init_schema(conn)
    sci = tmp_path / "ztf_x_sciimg.fits"
    jid = conn.execute("INSERT INTO jobs (patch_id, ra, dec, night, filtercode, field, ccdid, qid, filefracday, irsa_frame_url, status, "
                       "raw_fits_path) VALUES ('p', 0, 0, 'n', 'zr', 1, 1, 1, 'f', 'u', 'detected', ?)", (str(sci),)).lastrowid
    conn.commit()
    job = conn.execute("SELECT * FROM jobs WHERE id = ?", (jid,)).fetchone()
    dest = frun.ensure_mask(conn, job, (10, 10), downloader=lambda url, d, shape: None)
    assert dest.name == "ztf_x_mskimg.fits" and not conn.in_transaction
    other = db.get_connection(tmp_path / "t.db")
    other.execute("UPDATE jobs SET error = 'x' WHERE id = ?", (jid,)); other.commit()     # a second writer is not blocked
