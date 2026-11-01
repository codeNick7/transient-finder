#!/usr/bin/env python
"""Download the real FITS files for every 'pending' job row, storing them under
config.storage.raw_data_root/<patch_id>/<night>/ and updating job status."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transient_finder import config as config_module
from transient_finder import db
from transient_finder import storage
from transient_finder.ingestion import irsa_client


def main():
    config = config_module.load_config()
    raw_data_root = config["storage"]["raw_data_root"]
    max_attempts = config["ingestion"]["max_attempts"]

    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)

    # 'download_error' rows are retried until max_attempts (amendment A3.1). Processing errors
    # use status 'error' and are deliberately NOT re-downloaded here.
    rows = conn.execute(
        "SELECT * FROM jobs WHERE status = 'pending' "
        "OR (status = 'download_error' AND attempts < ?)", (max_attempts,)).fetchall()
    print(f"[download] {len(rows)} job(s) to download (pending or retryable)")
    if rows:
        storage.check_free_space(raw_data_root, config["storage"]["min_free_space_gb"])

    downloaded, failed = 0, 0
    for row in rows:
        dest_dir = raw_data_root / row["patch_id"] / row["night"]
        filename = Path(row["irsa_frame_url"]).name
        dest_path = dest_dir / filename
        try:
            irsa_client.download_frame(row["irsa_frame_url"], dest_path)
            conn.execute(
                "UPDATE jobs SET status = 'downloaded', raw_fits_path = ?, error = NULL, "
                "attempts = attempts + 1, updated_at = datetime('now') WHERE id = ?",
                (str(dest_path), row["id"]),
            )
            downloaded += 1
        except Exception as exc:
            attempts = row["attempts"] + 1
            status = "download_error" if attempts < max_attempts else "download_failed"
            conn.execute(
                "UPDATE jobs SET status = ?, error = ?, attempts = ?, updated_at = datetime('now') "
                "WHERE id = ?",
                (status, str(exc), attempts, row["id"]),
            )
            print(f"[download] job {row['id']}: {status} (attempt {attempts}/{max_attempts}) — {exc}")
            failed += 1
        conn.commit()

    print(f"[download] {downloaded} downloaded, {failed} failed")


if __name__ == "__main__":
    main()
