"""link_tracklets.py + score_tracklets.py on candidate rows inserted directly (no FITS needed —
these scripts only read candidates' ra/dec/obsmjd/mag)."""
import json
import sqlite3

import numpy as np
import pytest

from tests.scripts.conftest import insert_job, run_script
from transient_finder import db

V, ANGLE = 0.05, np.radians(30)  # deg/day; same proven scenario as tests/component
RA0, DEC0 = 149.96, 9.975         # chosen so the mover stays inside the 300" query box
LINK_ARGS = ["--patch-id", "p1", "--filtercode", "zr", "--ra", "150.0", "--dec", "10.0",
             "--radius-arcsec", "300", "--velocity-min", "0.045", "--velocity-max", "0.055",
             "--angle-min", "25", "--angle-max", "35", "--dx-arcsec", "5", "--num-results", "1"]


def _insert_candidate(conn, job_id, ra, dec, mjd, mag=18.0):
    cur = conn.execute(
        """INSERT INTO candidates (job_id, patch_id, night, filtercode, x_image, y_image, ra, dec,
               mag_auto, diff_image_path, obsmjd, epoch_mid_mjd)
           VALUES (?, 'p1', 'n', 'zr', 0, 0, ?, ?, ?, 'unused', ?, ?)""",
        (job_id, ra, dec, mag, mjd - 16.0 / 86400, mjd))  # obsmjd 16 s before mid-exposure, as on real frames
    return cur.lastrowid


@pytest.fixture
def mover_candidates(temp_env):
    conn = temp_env["conn"]
    rng = np.random.default_rng(42)
    mover_ids = []
    for t in (0.0, 1.0, 2.0):
        job = insert_job(conn, obsmjd=60000.0 + t, status="detected", epoch_mid_mjd=60000.0 + t)
        mover_ids.append(_insert_candidate(conn, job, RA0 + V * t * np.cos(ANGLE),
                                           DEC0 + V * t * np.sin(ANGLE), 60000.0 + t))
        for _ in range(40):
            _insert_candidate(conn, job, 150.0 + rng.uniform(-0.02, 0.02),
                              10.0 + rng.uniform(-0.02, 0.02), 60000.0 + t)
    conn.commit()
    return {**temp_env, "mover_ids": mover_ids}


def test_link_tracklets_stores_the_injected_mover(mover_candidates, monkeypatch):
    run_script("link_tracklets.py", *LINK_ARGS, monkeypatch=monkeypatch)
    conn = mover_candidates["conn"]
    rows = conn.execute("SELECT * FROM tracklets").fetchall()
    assert len(rows) == 1
    members = {r[0] for r in conn.execute(
        "SELECT candidate_id FROM tracklet_members WHERE tracklet_id=?", (rows[0]["id"],))}
    assert members >= set(mover_candidates["mover_ids"])          # authoritative membership
    assert set(json.loads(rows[0]["candidate_ids"])) == members   # legacy copy kept in sync
    assert np.hypot(rows[0]["vra"], rows[0]["vdec"]) == pytest.approx(V, abs=0.01)
    # linked on MID-EXPOSURE epochs (amendment T-e), not the raw OBSMJD 16 s earlier
    assert rows[0]["tmin"] == pytest.approx(60000.0, abs=1e-9)
    assert rows[0]["tmax"] == pytest.approx(60002.0, abs=1e-9)


def test_link_tracklets_memory_gate_refusal_writes_nothing_and_does_not_crash(mover_candidates, monkeypatch):
    # Guard: if the pre-gate ever regresses, fail fast instead of building a multi-TB grid
    # (this exact test spiked the machine's memory on 2026-10-30 before amendment A0.6).
    from tests.unit.test_find_asteroids_direction_grid_gate import GuardedDirections
    from transient_finder.linking import find_asteroids_client
    monkeypatch.setattr(find_asteroids_client, "SearchDirections", GuardedDirections)
    args = list(LINK_ARGS)
    args[args.index("--velocity-max") + 1] = "5"
    args[args.index("--angle-min") + 1] = "0"
    args[args.index("--angle-max") + 1] = "360"
    args[args.index("--dx-arcsec") + 1] = "0.5"
    run_script("link_tracklets.py", *args, monkeypatch=monkeypatch)
    assert mover_candidates["conn"].execute("SELECT COUNT(*) FROM tracklets").fetchone()[0] == 0


def test_link_tracklets_rerun_does_not_duplicate(mover_candidates, monkeypatch):
    # Review B5 (was a strict xfail until A6.6): re-running used to insert duplicate tracklets.
    run_script("link_tracklets.py", *LINK_ARGS, monkeypatch=monkeypatch)
    run_script("link_tracklets.py", *LINK_ARGS, monkeypatch=monkeypatch)
    assert mover_candidates["conn"].execute("SELECT COUNT(*) FROM tracklets").fetchone()[0] == 1
    other = list(LINK_ARGS); other[other.index("--dx-arcsec") + 1] = "6"     # a different run is kept
    run_script("link_tracklets.py", *other, monkeypatch=monkeypatch)
    assert mover_candidates["conn"].execute("SELECT COUNT(*) FROM tracklets").fetchone()[0] == 2


def _insert_tracklet(conn, candidate_ids):
    cur = conn.execute("INSERT INTO tracklets (patch_id, filtercode, candidate_ids) VALUES ('p1','zr',?)",
                       (json.dumps(candidate_ids),))
    db.add_tracklet_members(conn, cur.lastrowid, candidate_ids)
    conn.commit()
    return cur.lastrowid


def test_dangling_tracklet_member_is_rejected_by_the_database(mover_candidates):
    # Risk #16 / F4: a tracklet pointing at a deleted candidate used to be possible (JSON ids).
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        _insert_tracklet(mover_candidates["conn"], [999_999, 999_998])


def test_deleting_a_candidate_a_tracklet_uses_is_rejected(mover_candidates):
    conn = mover_candidates["conn"]
    _insert_tracklet(conn, mover_candidates["mover_ids"])
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        conn.execute("DELETE FROM candidates WHERE id=?", (mover_candidates["mover_ids"][0],))


def test_score_tracklets_scores_valid_and_records_error_for_degenerate(mover_candidates, monkeypatch):
    conn = mover_candidates["conn"]
    good = _insert_tracklet(conn, list(reversed(mover_candidates["mover_ids"])))  # unsorted on purpose
    degenerate = _insert_tracklet(conn, mover_candidates["mover_ids"][:1])  # 1 obs: digest2 must refuse

    run_script("score_tracklets.py", "--patch-id", "p1", "--filtercode", "zr", monkeypatch=monkeypatch)

    g = conn.execute("SELECT * FROM tracklet_scores WHERE tracklet_id=?", (good,)).fetchone()
    assert g["error"] is None
    assert 0.0 <= g["neo_score"] <= 100.0
    assert g["worth_review"] == int(g["neo_score"] >= mover_candidates["config"]["digest2"]["neo_score_threshold"])
    assert json.loads(g["noid_json"])["NEO"] == pytest.approx(g["neo_score"])

    d = conn.execute("SELECT * FROM tracklet_scores WHERE tracklet_id=?", (degenerate,)).fetchone()
    assert d["error"] is not None and d["neo_score"] is None and d["worth_review"] == 0


def test_score_tracklets_reads_members_not_the_legacy_json(mover_candidates, monkeypatch):
    conn = mover_candidates["conn"]
    tid = conn.execute("INSERT INTO tracklets (patch_id, filtercode, candidate_ids) VALUES ('p1','zr','[]')").lastrowid
    db.add_tracklet_members(conn, tid, mover_candidates["mover_ids"])  # JSON stale, members real
    conn.commit()
    run_script("score_tracklets.py", "--patch-id", "p1", "--filtercode", "zr", monkeypatch=monkeypatch)
    row = conn.execute("SELECT error, neo_score FROM tracklet_scores WHERE tracklet_id=?", (tid,)).fetchone()
    assert row["error"] is None and row["neo_score"] is not None


def test_score_tracklets_rerun_only_scores_unscored(mover_candidates, monkeypatch):
    conn = mover_candidates["conn"]
    _insert_tracklet(conn, mover_candidates["mover_ids"])
    run_script("score_tracklets.py", "--patch-id", "p1", "--filtercode", "zr", monkeypatch=monkeypatch)
    run_script("score_tracklets.py", "--patch-id", "p1", "--filtercode", "zr", monkeypatch=monkeypatch)
    assert conn.execute("SELECT COUNT(*) FROM tracklet_scores").fetchone()[0] == 1
