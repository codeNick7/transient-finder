import time
from pathlib import Path


def referenced_paths(conn) -> set[Path]:
    """Every file the database still points at (review B8: retention used to delete FITS that
    candidates' cutouts, re-scoring and the dashboard depend on)."""
    sqls = ["SELECT raw_fits_path FROM jobs", "SELECT mask_path FROM jobs",
            "SELECT science_image_path FROM candidates", "SELECT template_image_path FROM candidates",
            "SELECT diff_image_path FROM candidates", "SELECT path FROM reference_images"]
    out = set()
    for sql in sqls:
        try:
            out |= {Path(r[0]).resolve() for r in conn.execute(sql) if r[0]}
        except Exception:  # a table/column not present in an older DB: nothing referenced there
            continue
    return out


def find_expired_files(raw_data_root: Path, retention_days: float, conn=None) -> list[Path]:
    """List files under raw_data_root older than retention_days (by mtime) that the database does
    NOT reference (pass conn; without it nothing is protected - only for an empty/test tree).
    Pure/read-only - deletes nothing. Approved-candidate metadata lives in SQLite."""
    raw_data_root = Path(raw_data_root)
    if not raw_data_root.exists():
        return []
    protected = referenced_paths(conn) if conn is not None else set()
    cutoff = time.time() - retention_days * 86400
    expired = []
    for path in raw_data_root.rglob("*"):
        if path.is_file() and path.stat().st_mtime < cutoff and path.resolve() not in protected:
            expired.append(path)
    return expired


def cleanup(paths: list[Path], dry_run: bool = True) -> list[Path]:
    """Delete the given paths. dry_run=True (the default) only reports what WOULD be deleted —
    real deletion requires the caller to explicitly pass dry_run=False. Never called with
    dry_run=False against real data without a human decision to do so."""
    acted_on = []
    for path in paths:
        path = Path(path)
        if dry_run:
            acted_on.append(path)
            continue
        if path.exists():
            path.unlink()
            acted_on.append(path)
    return acted_on
