"""A10: stage order follows the data dependencies, a failed stage stops the run and is recorded,
one run per campaign at a time (stale locks are taken over), and the soak signature ignores ids."""
import os
import subprocess

import pytest

from transient_finder import campaigns, db, pipeline
from transient_finder.timeline import TimeWindow


@pytest.fixture
def env(tmp_path):
    conn = db.get_connection(tmp_path / "t.db"); db.init_schema(conn)
    cid = campaigns.ensure_campaign(conn, "camp", TimeWindow.from_iso("2021-01-04T00:00", "2021-01-05T00:00"))["id"]
    for f in ("zg", "zr"):
        conn.execute("INSERT INTO jobs (patch_id, ra, dec, night, filtercode, field, ccdid, qid, filefracday, irsa_frame_url, status, "
                     "campaign_id) VALUES ('camp', 0, 0, 'n', ?, 1, 1, 1, ?, ?, 'detected', ?)", (f, f, f, cid))
    conn.commit()
    return conn, db.get_campaign(conn, "camp"), tmp_path


def test_stage_order_respects_dependencies():
    s = list(pipeline.STAGES)
    for before, after in [("detect", "classify"), ("streaks", "filter"), ("stars", "filter"), ("filter", "trails"), ("filter", "link"),
                          ("trails", "crossref"), ("link", "crossref"), ("skybot", "crossref"), ("crossref", "label"), ("label", "audit")]:
        assert s.index(before) < s.index(after), (before, after)


def test_per_band_stages_expand_and_label_gets_the_truth_file(env):
    conn, camp, _ = env
    cmds = pipeline.stage_commands(conn, camp, "detect", {}, False)
    assert [c[-1] for c in cmds] == ["zg", "zr"]
    lab = pipeline.stage_commands(conn, camp, "label", {"camp": ["/x/truth.json"]}, False)[0]
    assert lab[-2:] == ["--mpc-truth", "camp=/x/truth.json"]


def test_failed_stage_stops_the_run_and_is_recorded(env):
    conn, camp, tmp = env
    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1 if "filter_candidates.py" in cmd[3] else 0, "out\n", "boom")

    res = pipeline.run(conn, camp, ["streaks", "filter", "trails"], tmp / "logs", {}, runner=runner)
    assert [r["status"] for r in res] == ["ok", "failed"]
    assert not any("measure_trails.py" in c[3] for c in calls)
    rows = conn.execute("SELECT stage, status FROM runs ORDER BY id").fetchall()
    assert [tuple(r) for r in rows] == [("streaks", "ok"), ("filter", "failed")]
    assert (tmp / "logs" / "camp.log").exists() and not (tmp / "logs" / "locks" / "camp.lock").exists()


def test_a_live_lock_refuses_and_a_stale_lock_is_taken_over(env):
    conn, camp, tmp = env
    lock = tmp / "logs" / "locks" / "camp.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text(str(os.getpid()))                    # this process: alive
    with pytest.raises(pipeline.Locked):
        pipeline.run(conn, camp, ["audit"], tmp / "logs", {}, runner=lambda c, **k: subprocess.CompletedProcess(c, 0, "", ""))
    lock.write_text("999999")                            # no such process: stale
    res = pipeline.run(conn, camp, ["audit"], tmp / "logs", {}, runner=lambda c, **k: subprocess.CompletedProcess(c, 0, "", ""))
    assert res[0]["status"] == "ok" and not lock.exists()


def test_content_signature_ignores_ids_and_timestamps(env):
    conn, camp, _ = env
    a = pipeline.content_signature(conn, camp["id"])
    conn.execute("INSERT INTO runs (campaign_id, stage, status) VALUES (?, 'x', 'ok')", (camp["id"],)); conn.commit()
    assert pipeline.content_signature(conn, camp["id"]) == a
