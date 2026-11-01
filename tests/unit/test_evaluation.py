"""H2 measurement: AUC against hand-computed cases, truth matching moves MPC positions to the frame
epoch, and a filter that removes a truth object is reported by name."""
import json

import numpy as np
import pytest

from transient_finder import campaigns, db
from transient_finder.evaluation import measure, truth
from transient_finder.timeline import TimeWindow


def test_auc_hand_computed():
    assert measure.auc([1.0, 0.9], [0.1, 0.2]) == 1.0
    assert measure.auc([0.1], [0.9]) == 0.0
    assert measure.auc([0.5], [0.5]) == 0.5                     # tie counts half
    assert measure.auc([0.8, 0.3], [0.5, 0.1]) == 0.75          # 3 of 4 pairs ordered
    assert measure.auc([], [0.1]) is None


@pytest.fixture
def env(tmp_path):
    conn = db.get_connection(tmp_path / "t.db")
    db.init_schema(conn)
    cid = campaigns.ensure_campaign(conn, "c", TimeWindow.from_iso("2021-01-04T00:00", "2021-01-05T00:00"))["id"]
    job = conn.execute("INSERT INTO jobs (patch_id, ra, dec, night, filtercode, field, ccdid, qid, filefracday, "
                       "irsa_frame_url, status, campaign_id, epoch_mid_mjd) VALUES ('c', 0, 0, '2021-01-04', 'zr', "
                       "1, 1, 1, 'f', 'u', 'detected', ?, 59218.1)", (cid,)).lastrowid
    return conn, cid, job, tmp_path


def _cand(conn, job, ra, dec, reason="", rb=None):
    return conn.execute("INSERT INTO candidates (job_id, patch_id, night, filtercode, ra, dec, diff_image_path, "
                        "rejection_reason, rb_score) VALUES (?, 'c', 'n', 'zr', ?, ?, 'd', ?, ?)",
                        (job, ra, dec, reason, rb)).lastrowid


def test_mpc_truth_is_moved_to_the_frame_epoch_before_matching(env):
    conn, cid, job, tmp = env
    # object moving +360"/h in Dec; observation 30 s before the frame's mid-exposure -> +3" at the frame
    obs = [{"utc": "2021-01-04T02:23:00", "mjd": 59218.1 - 30 / 86400, "ra_deg": 10.0, "dec_deg": 5.0},
           {"utc": "2021-01-04T03:23:00", "mjd": 59218.1 - 30 / 86400 + 1 / 24, "ra_deg": 10.0, "dec_deg": 5.1}]
    path = tmp / "truth.json"
    path.write_text(json.dumps({"object": "Obj", "observations": obs}))
    at_epoch = _cand(conn, job, 10.0, 5.0 + 3.0 / 3600)
    _cand(conn, job, 10.0, 5.0 - 2.0 / 3600)           # 5" from the epoch position: not the match
    assert truth.mpc_truth(conn, path, cid) == {at_epoch: "Obj"}


def test_filter_report_names_every_truth_object_a_filter_loses(env):
    conn, cid, job, _ = env
    real = _cand(conn, job, 1.0, 1.0, reason="cosmic_ray", rb=0.9)
    kept = _cand(conn, job, 2.0, 2.0, reason="", rb=0.8)
    for i in range(4):
        _cand(conn, job, 3.0 + i, 3.0, reason="edge" if i < 2 else "", rb=0.1 * i)
    r = measure.filter_report(conn, cid, {real: "Phaethon", kept: "Philippina"})
    assert r["per_filter"]["cosmic_ray"]["truth_lost"] == [f"Phaethon (cand {real})"]
    assert r["per_filter"]["edge"]["removed"] == 2 and r["per_filter"]["edge"]["truth_lost"] == []
    assert r["truth_passed"] == 1 and r["passed"] == 3
    assert r["truth_lost"] == [f"Phaethon (cand {real}): cosmic_ray"]
    assert r["braai"]["auc_truth_vs_all_rest"] == 1.0
