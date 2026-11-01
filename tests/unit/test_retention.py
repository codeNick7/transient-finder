import os
import time

from transient_finder.retention import cleanup, find_expired_files


def test_find_expired_files_only_returns_old_files(tmp_path):
    old_file = tmp_path / "old.fits"
    new_file = tmp_path / "new.fits"
    old_file.write_text("old")
    new_file.write_text("new")

    old_time = time.time() - 40 * 86400  # 40 days ago
    os.utime(old_file, (old_time, old_time))

    expired = find_expired_files(tmp_path, retention_days=30)
    assert old_file in expired
    assert new_file not in expired


def test_find_expired_files_on_nonexistent_root_returns_empty():
    assert find_expired_files("/does/not/exist", retention_days=30) == []


def test_cleanup_dry_run_does_not_delete(tmp_path):
    f = tmp_path / "a.fits"
    f.write_text("data")

    acted = cleanup([f], dry_run=True)
    assert acted == [f]
    assert f.exists()  # still there - dry run only reports


def test_cleanup_real_run_deletes(tmp_path):
    f = tmp_path / "a.fits"
    f.write_text("data")

    acted = cleanup([f], dry_run=False)
    assert acted == [f]
    assert not f.exists()


def test_files_the_database_references_are_never_expired(tmp_path):
    # review B8
    import os
    import time as _t
    from transient_finder import db
    old = _t.time() - 90 * 86400
    kept, orphan = tmp_path / "sci.fits", tmp_path / "orphan.fits"
    for p in (kept, orphan):
        p.write_bytes(b"x"); os.utime(p, (old, old))
    conn = db.get_connection(tmp_path / "t.db"); db.init_schema(conn)
    conn.execute("INSERT INTO jobs (patch_id, ra, dec, night, filtercode, field, ccdid, qid, filefracday, irsa_frame_url, status, "
                 "raw_fits_path) VALUES ('p', 0, 0, 'n', 'zr', 1, 1, 1, 'f', 'u', 'detected', ?)", (str(kept),))
    conn.commit()
    expired = find_expired_files(tmp_path, retention_days=30, conn=conn)
    assert orphan in expired and kept not in expired
    assert cleanup(expired) == expired and kept.exists() and orphan.exists()   # dry run by default
