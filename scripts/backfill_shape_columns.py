#!/usr/bin/env python
"""One-time: fill candidates.a_image / b_image / theta_image (amendment H1) for candidates stored
before those columns existed, from the SAME SExtractor catalog that produced them
(diffs/catalog_job_<id>.cat, written in the same process_band run). Rows are matched by their exact
X_IMAGE/Y_IMAGE text values; a job whose catalog is missing or does not match its stored
candidates one-to-one is reported and left untouched - never guessed.

    .venv/bin/python scripts/backfill_shape_columns.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astropy.io import ascii as astropy_ascii

from transient_finder import config as config_module
from transient_finder import db


def backfill_job(conn, job_id: int, catalog_path: Path) -> str | None:
    """Fill one job; returns None on success or the reason it was skipped."""
    if not catalog_path.exists():
        return f"catalog missing: {catalog_path}"
    table = astropy_ascii.read(catalog_path, format="sextractor")
    shape = {(float(r["X_IMAGE"]), float(r["Y_IMAGE"])): (float(r["A_IMAGE"]), float(r["B_IMAGE"]),
                                                          float(r["THETA_IMAGE"])) for r in table}
    rows = conn.execute("SELECT id, x_image, y_image FROM candidates WHERE job_id = ?", (job_id,)).fetchall()
    if len(rows) != len(table) or len(shape) != len(table):
        return f"catalog has {len(table)} rows ({len(shape)} distinct positions), DB has {len(rows)}"
    unmatched = [r["id"] for r in rows if (r["x_image"], r["y_image"]) not in shape]
    if unmatched:
        return f"{len(unmatched)} candidate(s) have no catalog row at their position"
    conn.executemany("UPDATE candidates SET a_image = ?, b_image = ?, theta_image = ? WHERE id = ?",
                     [(*shape[(r["x_image"], r["y_image"])], r["id"]) for r in rows])
    return None


def main():
    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    jobs = conn.execute("SELECT DISTINCT c.job_id, c.diff_image_path FROM candidates c "
                        "WHERE c.a_image IS NULL GROUP BY c.job_id").fetchall()
    done, skipped = 0, {}
    for j in jobs:
        reason = backfill_job(conn, j["job_id"], Path(j["diff_image_path"]).parent / f"catalog_job_{j['job_id']}.cat")
        if reason:
            skipped[j["job_id"]] = reason
        else:
            done += 1
        conn.commit()
    print(f"[backfill_shape_columns] {done} job(s) filled; skipped: {skipped or 'none'}")


if __name__ == "__main__":
    main()
