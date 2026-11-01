"""Shared fixtures for script-level characterisation tests (amendment A0.4).

Every test here runs a REAL script's main() against a throwaway config (temp SQLite DB, temp
raw-data root) selected via the TRANSIENT_FINDER_CONFIG env var — never the real
data/transient_finder.db. Known bugs from docs/plan/review_2026-10-30.md are pinned as tests of
the CORRECT behaviour marked xfail(strict=True): they document the bug today and turn into a
hard failure (XPASS) the moment the fix lands, forcing the marker's removal.

Mutation checks (amendment ground rule 1): set TF_SCRIPT_MUTATION to a JSON object
{"script": "process_band.py", "old": "...", "new": "..."} and run_script() executes that script
with the one textual replacement applied (and fails loudly if `old` isn't found). Used only to
prove a test catches a deliberately broken script; never set in normal runs.
"""
import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest
import yaml
from astropy.io import fits

from tests.component.synthetic import make_reference_frame, make_star_field_frame
from transient_finder import campaigns, db
from transient_finder.timeline import TimeWindow
from transient_finder.config import CONFIG_ENV_VAR, DEFAULT_CONFIG_PATH, REPO_ROOT

SCRIPTS_DIR = REPO_ROOT / "scripts"
P1_WINDOW = ("2023-02-24T00:00", "2023-03-02T00:00")
MID_EXPOSURE_OFFSET_DAYS = 16.0 / 86400  # OBSMJD -> mid-exposure for a 30 s ZTF frame (V14)


@pytest.fixture
def temp_env(tmp_path, monkeypatch):
    """Real project config with every path redirected into tmp_path."""
    config = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    config["database"]["path"] = str(tmp_path / "test.db")
    config["storage"]["raw_data_root"] = str(tmp_path / "raw")
    config["storage"]["min_free_space_gb"] = 0.001
    config["celestrak"]["tle_cache_path"] = str(tmp_path / "tle_cache.txt")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    monkeypatch.setenv(CONFIG_ENV_VAR, str(config_path))

    conn = db.get_connection(Path(config["database"]["path"]))
    db.init_schema(conn)
    # Default campaign "p1" whose window covers every synthetic epoch used in these tests
    # (MJD 60000-60003 = 2023-02-25..28).
    campaigns.ensure_campaign(conn, "p1", TimeWindow.from_iso(*P1_WINDOW))
    return {"tmp": tmp_path, "config": config, "config_path": config_path, "conn": conn,
            "raw": tmp_path / "raw"}


def run_script(name: str, *args: str, monkeypatch) -> None:
    """Execute scripts/<name>'s main() with the given argv, in-process."""
    path = SCRIPTS_DIR / name
    source = path.read_text()
    mutation = os.environ.get("TF_SCRIPT_MUTATION")
    if mutation:
        m = json.loads(mutation)
        if m["script"] == name:
            assert m["old"] in source, f"mutation target not found in {name}: {m['old']!r}"
            source = source.replace(m["old"], m["new"], 1)
    monkeypatch.setattr(sys, "argv", [str(path), *args])
    namespace = {"__name__": "__script_under_test__", "__file__": str(path)}
    exec(compile(source, str(path), "exec"), namespace)
    namespace["main"]()


def insert_job(conn: sqlite3.Connection, *, patch_id="p1", filtercode="zr", night="2021-01-01",
               obsmjd=60000.0, status="downloaded", raw_fits_path=None, url=None,
               campaign_id=1, epoch_mid_mjd=None) -> int:
    """epoch_mid_mjd is only set for jobs inserted as already-processed ('detected') unless
    given explicitly - for 'downloaded' jobs process_band must derive it from the real header."""
    if epoch_mid_mjd is None and status == "detected":
        epoch_mid_mjd = obsmjd + MID_EXPOSURE_OFFSET_DAYS
    cur = conn.execute(
        """INSERT INTO jobs (patch_id, ra, dec, night, filtercode, field, ccdid, qid,
               filefracday, irsa_frame_url, status, raw_fits_path, obsmjd, campaign_id,
               epoch_mid_mjd)
           VALUES (?, 150.0, 10.0, ?, ?, 1, 1, 1, ?, ?, ?, ?, ?, ?, ?)""",
        (patch_id, night, filtercode, f"{obsmjd:.6f}",
         url or f"https://example.invalid/{patch_id}/{filtercode}/{obsmjd}.fits",
         status, raw_fits_path, obsmjd, campaign_id, epoch_mid_mjd),
    )
    conn.commit()
    return cur.lastrowid


NIGHT_MJDS = [60000.0, 60001.0, 60002.0]


@pytest.fixture
def synthetic_band(temp_env):
    """3 real synthetic FITS frames on disk (static stars + one mover) registered as
    'downloaded' jobs for patch p1 / band zr — the input process_band.py expects."""
    jobs, truths = [], []
    for i, mjd in enumerate(NIGHT_MJDS):
        hdu, truth = make_star_field_frame(mjd=mjd, t_days=mjd - NIGHT_MJDS[0], seed=100 + i)
        path = temp_env["raw"] / "p1" / f"night{i}" / f"sci_{i}.fits"
        path.parent.mkdir(parents=True, exist_ok=True)
        fits.writeto(path, hdu.data, header=hdu.header)
        jobs.append(insert_job(temp_env["conn"], night=f"2023-02-{25 + i:02d}", obsmjd=mjd,
                               raw_fits_path=str(path)))
        truths.append(truth)
    ref_path = write_reference(temp_env)
    return {**temp_env, "job_ids": jobs, "truths": truths, "reference_path": ref_path}


REFERENCE_END_JD = 2458849.5  # 2020-01-01: entirely before the p1 window (2023-02-24) - valid


def write_reference(env, *, filtercode="zr", end_jd=REFERENCE_END_JD, **kwargs):
    """Place an IRSA-style reference where process_band looks for it (field 1, ccd 1, q 1 -
    insert_job's defaults), so no download happens."""
    from transient_finder.detection.reference_images import reference_filename
    path = env["raw"] / "references" / reference_filename(1, 1, 1, filtercode)
    path.parent.mkdir(parents=True, exist_ok=True)
    make_reference_frame(end_jd=end_jd, **kwargs).writeto(path, overwrite=True)
    return path
