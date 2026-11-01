from astropy.io import fits

from tests.component.synthetic import make_star_field_frame
from tests.scripts.conftest import insert_job, run_script

ARGS = ["--campaign", "old", "--start", "2023-02-24T00:00", "--end", "2023-03-02T00:00",
        "--ra", "150", "--dec", "10", "--radius-arcsec", "300"]


def _legacy_job(env, mjd, name):
    """A job as it existed before the timeline core: no campaign, no epoch."""
    hdu, _ = make_star_field_frame(mjd=mjd, t_days=0, seed=1)
    path = env["tmp"] / f"{name}.fits"
    fits.writeto(path, hdu.data, header=hdu.header)
    job = insert_job(env["conn"], patch_id="old", obsmjd=mjd, status="detected", raw_fits_path=str(path),
                     campaign_id=None, url=f"https://x/{name}")
    env["conn"].execute("UPDATE jobs SET epoch_mid_mjd = NULL WHERE id = ?", (job,))  # truly pre-timeline
    return job


def _legacy_candidate(conn, job, **cols):
    keys = ["job_id", "patch_id", "night", "filtercode", "ra", "dec", "diff_image_path", *cols]
    vals = [job, "old", "n", "zr", 150.0, 10.0, "d", *cols.values()]
    cur = conn.execute(f"INSERT INTO candidates ({','.join(keys)}) VALUES ({','.join('?' * len(keys))})", vals)
    return cur.lastrowid


def test_migration_attaches_backfills_refuses_and_clears_stale_satellites(temp_env, monkeypatch):
    conn = temp_env["conn"]
    inside = _legacy_job(temp_env, 60000.0, "inside")
    outside = _legacy_job(temp_env, 60010.0, "outside")       # 2023-03-07: after the window
    sat_only = _legacy_candidate(conn, inside, tle_match="RAVAN", tle_sep_arcmin=1.0,
                                 gaia_source_id="123", match_status="known_satellite")
    asteroid = _legacy_candidate(conn, inside, tle_match="RAVAN", tle_sep_arcmin=1.0,
                                 skybot_match="2024 YR4", skybot_sep_arcsec=253.1,
                                 match_status="known_asteroid_distant")
    untouched = _legacy_candidate(conn, outside, tle_match="X", match_status="known_satellite")
    conn.commit()

    run_script("migrate_timeline.py", *ARGS, monkeypatch=monkeypatch)

    job = conn.execute("SELECT * FROM jobs WHERE id=?", (inside,)).fetchone()
    camp = conn.execute("SELECT * FROM campaigns WHERE name='old'").fetchone()
    assert job["campaign_id"] == camp["id"] and job["epoch_source"] == "SHUTOPEN/SHUTCLSD"
    assert abs((job["epoch_mid_mjd"] - 60000.0) * 86400 - 16.0) < 1e-3
    assert conn.execute("SELECT epoch_mid_mjd FROM candidates WHERE id=?", (sat_only,)).fetchone()[0] == job["epoch_mid_mjd"]

    out = conn.execute("SELECT campaign_id, epoch_mid_mjd FROM jobs WHERE id=?", (outside,)).fetchone()
    assert tuple(out) == (None, None)  # refused: never attached to a window it isn't in

    r = conn.execute("SELECT * FROM candidates WHERE id=?", (sat_only,)).fetchone()
    assert (r["tle_match"], r["tle_check_status"], r["match_status"]) == (None, "invalidated_stale_elements", "known_star")
    r = conn.execute("SELECT * FROM candidates WHERE id=?", (asteroid,)).fetchone()
    assert (r["tle_match"], r["match_status"]) == (None, "known_asteroid_distant")
    assert conn.execute("SELECT tle_match FROM candidates WHERE id=?", (untouched,)).fetchone()[0] == "X"

    snapshot = [tuple(r) for r in conn.execute("SELECT * FROM candidates ORDER BY id")]
    run_script("migrate_timeline.py", *ARGS, monkeypatch=monkeypatch)  # idempotent
    assert [tuple(r) for r in conn.execute("SELECT * FROM candidates ORDER BY id")] == snapshot
