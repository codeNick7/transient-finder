"""H3: automatic labels follow their stated rules (a real match wins, satellites are their own class,
only unambiguous filters make 'bogus'), the review queue is stratified, reproducible and keeps its
size when a stratum is small, and agreement is computed on reviewed candidates only."""
import pytest

from transient_finder import campaigns, db, labels
from transient_finder.timeline import TimeWindow


@pytest.fixture
def env(tmp_path):
    conn = db.get_connection(tmp_path / "t.db"); db.init_schema(conn)
    cid = campaigns.ensure_campaign(conn, "c", TimeWindow.from_iso("2021-01-04T00:00", "2021-01-05T00:00"))["id"]
    jid = conn.execute("INSERT INTO jobs (patch_id, ra, dec, night, filtercode, field, ccdid, qid, filefracday, irsa_frame_url, "
                       "status, campaign_id, epoch_mid_mjd) VALUES ('c', 0, 0, 'n', 'zr', 1, 1, 1, 'f', 'u', 'detected', ?, 59218.1)",
                       (cid,)).lastrowid
    return conn, cid, jid


def _cand(conn, jid, reason="", status="unmatched", streak=0, gaia=None, rb=0.1, trail=0):
    return conn.execute("INSERT INTO candidates (job_id, patch_id, night, filtercode, ra, dec, diff_image_path, rejection_reason, "
                        "match_status, on_streak, gaia_source_id, rb_score, trail_candidate) VALUES (?, 'c', 'n', 'zr', 1, 1, 'd', "
                        "?, ?, ?, ?, ?, ?)", (jid, reason, status, streak, gaia, rb, trail)).lastrowid


def test_auto_label_rules(env):
    conn, cid, jid = env
    ids = {"known": _cand(conn, jid, reason="cosmic_ray", status="known_asteroid"),   # real wins over a filter
           "near_only": _cand(conn, jid, status="asteroid_nearby_unconfirmed"),
           "streak": _cand(conn, jid, reason="satellite_streak", streak=1),
           "badpix": _cand(conn, jid, reason="bad_pixels;low_snr"),
           "cr": _cand(conn, jid, reason="cosmic_ray"),
           "dipole_star": _cand(conn, jid, reason="dipole", gaia="123"),
           "dipole_alone": _cand(conn, jid, reason="dipole"),
           "lowsnr": _cand(conn, jid, reason="low_snr")}
    conn.commit()
    labels.auto_label_campaign(conn, cid)
    got = {k: conn.execute("SELECT auto_label FROM candidates WHERE id = ?", (v,)).fetchone()[0] for k, v in ids.items()}
    assert got == {"known": "real", "near_only": None, "streak": "satellite", "badpix": "bogus", "cr": "bogus",
                   "dipole_star": "bogus", "dipole_alone": None, "lowsnr": None}


def test_review_queue_is_stratified_reproducible_and_fills_from_larger_strata(env):
    conn, cid, jid = env
    for _ in range(3):
        _cand(conn, jid, status="known_asteroid")              # only 3 'real'
    for _ in range(60):
        _cand(conn, jid, reason="cosmic_ray")
    for _ in range(60):
        _cand(conn, jid, rb=0.9)
    for _ in range(60):
        _cand(conn, jid, rb=0.01)
    conn.commit()
    labels.auto_label_campaign(conn, cid)
    q1 = labels.build_review_queue(conn, [cid], 40, seed=7)
    picked1 = sorted(r[0] for r in conn.execute("SELECT candidate_id FROM review_queue"))
    labels.build_review_queue(conn, [cid], 40, seed=7)
    picked2 = sorted(r[0] for r in conn.execute("SELECT candidate_id FROM review_queue"))
    assert picked1 == picked2 and len(picked1) == 40
    assert q1["auto_real"] == 3 and q1["auto_bogus"] + q1["passed_rb_high"] + q1["passed_rb_low"] == 37


def test_agreement_uses_reviewed_candidates_only(env):
    conn, cid, jid = env
    a = _cand(conn, jid, status="known_asteroid"); b = _cand(conn, jid, reason="cosmic_ray"); c = _cand(conn, jid, reason="cosmic_ray")
    _cand(conn, jid, reason="cosmic_ray")                      # not reviewed
    conn.commit()
    labels.auto_label_campaign(conn, cid)
    for i, lab in ((a, "approved"), (b, "rejected"), (c, "approved")):
        conn.execute("UPDATE candidates SET label = ? WHERE id = ?", (lab, i))
    conn.commit()
    r = labels.agreement(conn)
    assert r["reviewed_with_auto_label"] == 3 and r["agreement"] == pytest.approx(2 / 3, abs=1e-3)
    assert r["matrix"]["auto bogus / user approved"] == 1


def test_rebuilding_one_campaigns_queue_keeps_the_others(env, tmp_path):
    conn, cid, jid = env
    other = campaigns.ensure_campaign(conn, "other", TimeWindow.from_iso("2022-01-04T00:00", "2022-01-05T00:00"))["id"]
    ojob = conn.execute("INSERT INTO jobs (patch_id, ra, dec, night, filtercode, field, ccdid, qid, filefracday, irsa_frame_url, "
                        "status, campaign_id) VALUES ('o', 0, 0, 'n', 'zr', 1, 1, 1, 'g', 'v', 'detected', ?)", (other,)).lastrowid
    for _ in range(5):
        _cand(conn, jid, reason="cosmic_ray"); _cand(conn, ojob, reason="cosmic_ray")
    conn.commit()
    labels.auto_label_campaign(conn, cid); labels.auto_label_campaign(conn, other)
    labels.build_review_queue(conn, [other], 3, seed=1)
    labels.build_review_queue(conn, [cid], 3, seed=1)
    assert conn.execute("SELECT COUNT(*) FROM review_queue").fetchone()[0] == 6
