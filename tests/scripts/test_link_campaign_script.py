"""link_campaign.py end to end on DB rows: a Phaethon-like mover (1.2 deg/day, 5 frames per night,
2 nights) among noise and a stationary source -> one tracklet per night, one arc, digest2 scores;
stationary inputs flagged; re-running is a no-op; changed inputs re-link; unfiltered nights refused."""
import numpy as np

from tests.scripts.conftest import insert_job, run_script

V_DEG_DAY, PA = 1.2, np.radians(110.0)
NIGHTS = {"2023-02-25": 60000.30, "2023-02-26": 60001.30}


def _populate(conn, rng):
    mover_ids = {}
    for night, t0 in NIGHTS.items():
        for k in range(5):  # 14 min: > r_stat / v_min = 12 min, so stationarity can be proven
            t = t0 + k * 3.5 / 1440
            job = insert_job(conn, status="detected", night=night, obsmjd=t, epoch_mid_mjd=t)
            dt = t - 60000.30
            ra = 150.0 + V_DEG_DAY * dt * np.sin(PA) / np.cos(np.radians(10.0))
            dec = 10.0 + V_DEG_DAY * dt * np.cos(PA)
            rows = [(ra + rng.normal(0, 0.1 / 3600), dec + rng.normal(0, 0.1 / 3600), "mover"),
                    (150.5, 10.2, "star")]
            rows += [(150.0 + rng.uniform(-0.5, 2.0), 10.0 + rng.uniform(-2.0, 0.5), "noise") for _ in range(300)]
            for r, d, kind in rows:
                cid = conn.execute("INSERT INTO candidates (job_id, patch_id, night, filtercode, ra, dec, diff_image_path, "
                                   "epoch_mid_mjd, rejection_reason, mag_auto) VALUES (?, 'p1', ?, 'zr', ?, ?, 'd', ?, '', 16.0)",
                                   (job, night, r, d, t)).lastrowid
                if kind == "mover":
                    mover_ids.setdefault(night, []).append(cid)
    conn.commit()
    return mover_ids


def _tracklets(conn, kind):
    return conn.execute("SELECT * FROM tracklets WHERE kind = ? ORDER BY id", (kind,)).fetchall()


def test_link_campaign_end_to_end(temp_env, monkeypatch, capsys):
    conn = temp_env["conn"]
    movers = _populate(conn, np.random.default_rng(4))
    run_script("link_campaign.py", "--campaign", "p1", monkeypatch=monkeypatch)
    nightly = _tracklets(conn, "intra_night")
    mover_tracklets = [t for t in nightly if set(map(int, __import__("json").loads(t["candidate_ids"]))) in
                       [set(v) for v in movers.values()]]
    assert len(mover_tracklets) == 2
    speed = np.hypot(mover_tracklets[0]["ra_rate_arcsec_h"], mover_tracklets[0]["dec_rate_arcsec_h"])
    assert abs(speed - V_DEG_DAY * 150) < 2.0
    arcs = _tracklets(conn, "arc")
    mover_arcs = [a for a in arcs if set(__import__("json").loads(a["candidate_ids"])) == set(sum(movers.values(), []))]
    assert len(mover_arcs) == 1
    assert conn.execute("SELECT COUNT(*) FROM tracklet_scores WHERE tracklet_id = ? AND error IS NULL",
                        (mover_arcs[0]["id"],)).fetchone()[0] == 1
    star = conn.execute("SELECT stationary FROM candidates WHERE ra = 150.5 AND dec = 10.2").fetchall()
    assert {r[0] for r in star} == {1}
    assert conn.execute("SELECT COUNT(*) FROM candidates WHERE id IN (%s) AND stationary = 0" %
                        ",".join(map(str, sum(movers.values(), [])))).fetchone()[0] == 10

    ids_before = [t["id"] for t in _tracklets(conn, "intra_night") + _tracklets(conn, "arc")]
    run_script("link_campaign.py", "--campaign", "p1", monkeypatch=monkeypatch)
    assert [t["id"] for t in _tracklets(conn, "intra_night") + _tracklets(conn, "arc")] == ids_before   # no-op
    assert "same config and inputs already linked" in capsys.readouterr().out

    # one mover detection now fails a filter -> that night (and the arcs) are re-linked, 4 points left
    first = sorted(movers["2023-02-25"])[0]
    conn.execute("UPDATE candidates SET rejection_reason = 'edge' WHERE id = ?", (first,)); conn.commit()
    run_script("link_campaign.py", "--campaign", "p1", monkeypatch=monkeypatch)
    relinked = [t for t in _tracklets(conn, "intra_night") if t["night"] == "2023-02-25" and t["n"] == 4
                and first not in __import__("json").loads(t["candidate_ids"])]
    assert relinked and len(_tracklets(conn, "arc")) >= 1

    conn.execute("UPDATE candidates SET rejection_reason = NULL WHERE id = ?", (first,)); conn.commit()
    run_script("link_campaign.py", "--campaign", "p1", monkeypatch=monkeypatch)
    assert "night 2023-02-25: REFUSED" in capsys.readouterr().out
