#!/usr/bin/env python
"""One-time backfill: populate jobs.obsmjd from each already-downloaded FITS header's OBSMJD
keyword, for job rows seeded before obsmjd was added to the schema/seed_jobs.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astropy.io import fits

from transient_finder import config as config_module
from transient_finder import db


def main():
    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)

    rows = conn.execute(
        "SELECT id, raw_fits_path FROM jobs WHERE obsmjd IS NULL AND raw_fits_path IS NOT NULL"
    ).fetchall()
    print(f"[backfill_obsmjd] {len(rows)} job(s) missing obsmjd")

    updated = 0
    for row in rows:
        header = fits.getheader(row["raw_fits_path"])
        obsmjd = float(header["OBSMJD"])
        conn.execute("UPDATE jobs SET obsmjd = ? WHERE id = ?", (obsmjd, row["id"]))
        updated += 1
    conn.commit()
    print(f"[backfill_obsmjd] updated {updated} row(s)")


if __name__ == "__main__":
    main()
