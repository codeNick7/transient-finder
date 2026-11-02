"""Re-validation (plan revalidation_2026-11-01, R3): the tier rules at their boundaries,
not_observable is never confused with not_recovered, the SN assessment on a synthetic campaign,
and the parsers of the published records (OBS80, TNS page, Horizons, BTS CSV) on real lines."""
import json

import pytest

from transient_finder import campaigns, db
from transient_finder.evaluation import revalidation as R
from transient_finder.ingestion import horizons_client, mpc_client, published_catalogs
from transient_finder.timeline import TimeWindow

C = R._check


def _checks(n_pass, n_fail, n_na=0):
    return [C("p", True, 1, "")] * n_pass + [C("f", False, 0, "")] * n_fail + [C("n", None, None, "")] * n_na


def test_score_ignores_not_applicable_checks():
    assert R.score_and_tier(_checks(3, 1, 5), True, True, True, True) == (75.0, "confirmed")


@pytest.mark.parametrize("p,f,pos,real,tier", [
    (3, 1, True, True, "confirmed"),      # 75 = CONFIRMED_SCORE
    (2, 1, True, True, "likely"),         # 66.7 < 75
    (3, 1, True, False, "likely"),        # no evidence of a real object of its own
    (1, 1, True, True, "likely"),         # 50 = LIKELY_SCORE
    (1, 2, True, True, "weak"),           # 33 < 50
    (9, 0, False, True, "weak"),          # position disagrees -> never better than weak
])
def test_tier_boundaries(p, f, pos, real, tier):
    assert R.score_and_tier(_checks(p, f), True, True, pos, real)[1] == tier


def test_not_observable_and_not_recovered_are_distinct():
    assert R.score_and_tier(_checks(0, 0, 3), False, False, False, False) == (None, "not_observable")
    assert R.score_and_tier(_checks(0, 4), True, False, False, False)[1] == "not_recovered"


@pytest.fixture
def sn_env(tmp_path):
    conn = db.get_connection(tmp_path / "t.db"); db.init_schema(conn)
    cid = campaigns.ensure_campaign(conn, "reval-sn-x", TimeWindow.from_iso("2026-06-10T00:00", "2026-06-13T00:00"))["id"]
    jobs = []
    for k, (night, mjd) in enumerate([("2026-06-10", 61201.3), ("2026-06-11", 61202.3), ("2026-06-12", 61203.3)]):
        jobs.append(conn.execute("INSERT INTO jobs (patch_id, ra, dec, night, filtercode, field, ccdid, qid, filefracday, irsa_frame_url, "
                                 "status, campaign_id, epoch_mid_mjd) VALUES ('p', 30, 32, ?, 'zr', 1, 1, 1, ?, ?, 'detected', ?, ?)",
                                 (night, f"f{k}", f"u{k}", cid, mjd)).lastrowid)
    return conn, cid, jobs


def _sn_cand(conn, job, dra_arcsec, mag, rb=0.9, reason="", gaia=None, status="unmatched"):
    conn.execute("INSERT INTO candidates (job_id, patch_id, night, filtercode, ra, dec, diff_image_path, mag_auto, rb_score, "
                 "rejection_reason, gaia_source_id, match_status, stationary, photometry_unreliable) "
                 "VALUES (?, 'p', 'n', 'zr', ?, 32.0, 'd', ?, ?, ?, ?, ?, 0, 0)",
                 (job, 30.0 + dra_arcsec / 3600.0 / 0.8480, mag, rb, reason, gaia, status))


def test_sn_found_on_every_night_is_confirmed(sn_env):
    conn, cid, jobs = sn_env
    for j, m in zip(jobs, (16.3, 16.1, 16.2)):
        _sn_cand(conn, j, 0.3, m)
        _sn_cand(conn, j, 40.0, 19.0, rb=0.1)               # an unrelated detection far away
    conn.commit()
    r = R.assess_sn(conn, cid, 30.0, 32.0, "SN2026x", peak_mag=16.0)
    assert r["tier"] == "confirmed" and r["score"] == 100.0
    assert r["nights_recovered"] == ["2026-06-10", "2026-06-11", "2026-06-12"] and r["brightest_mag"] == 16.1


def test_sn_on_a_gaia_star_and_missed_nights_scores_lower(sn_env):
    conn, cid, jobs = sn_env
    _sn_cand(conn, jobs[0], 1.5, 18.9, rb=0.2, gaia="123")   # one detection, on a star, 1.5" off, faint
    conn.commit()
    r = R.assess_sn(conn, cid, 30.0, 32.0, "SN2026x", peak_mag=16.0)
    by = {c["check"]: c["passed"] for c in r["checks"]}
    assert by == {"recovered": False, "astrometry": False, "photometry_vs_peak": False, "passes_filters": True,
                  "braai_real": False, "persistent_fixed_position": False, "not_a_star": False, "not_a_moving_object": True}
    assert r["tier"] == "weak"


def test_sn_nothing_at_the_position_is_not_recovered_and_no_frames_is_not_observable(sn_env, tmp_path):
    conn, cid, jobs = sn_env
    _sn_cand(conn, jobs[0], 30.0, 17.0)
    conn.commit()
    assert R.assess_sn(conn, cid, 30.0, 32.0, "x", 16.0)["tier"] == "not_recovered"
    conn.execute("UPDATE jobs SET status = 'rejected_quality'"); conn.commit()
    assert R.assess_sn(conn, cid, 30.0, 32.0, "x", 16.0)["tier"] == "not_observable"


def test_obs80_parser_matches_the_stored_ground_truth():
    doc = json.load(open("docs/validation/phaethon_2021_01_ground_truth.json"))
    for o in doc["observations"]:
        p = mpc_client.parse_obs80(o["obs80"])
        assert p["mjd"] == pytest.approx(o["mjd"], abs=2e-6) and p["obscode"] == "I41"
        assert p["ra_deg"] == pytest.approx(o["ra_deg"], abs=1e-6) and p["dec_deg"] == pytest.approx(o["dec_deg"], abs=1e-6)
    assert mpc_client.parse_obs80("     K24Y04R  s2024 12 27.42128 1 + 1234.5678 - 2345.6789 + 3456.7890       I41") is None


def test_tns_page_parser():
    html = ('<div class="field field-radec"><span class="name">RA/DEC (2000)</span><b><div class="value">02:02:26.619 +32:04:21.69</b>'
            '</div><div class="alter-value">30.610912922528 +32.072692863452</div></div><div class="field field-type"><span class="name">'
            'Type</span><div class="value"><b>SN II</b></div></div><div class="field field-redshift"><span class="name">Redshift</span>'
            '<div class="value"><b>0.017569</b></div></div>')
    d = published_catalogs.parse_tns_page(html)
    assert d["type"] == "SN II" and d["redshift"] == "0.017569" and d["ra_deg"] == pytest.approx(30.610913)


def test_bts_csv_parser_converts_peak_time_and_coordinates():
    text = "\nZTFID,IAUID,RA,Dec,peakt,peakfilt,peakmag,type\nZTF26abbazdw,SN2026ovz,02:02:26.61,+32:04:21.6,3205.91,r,15.6159,-\n"
    (row,) = published_catalogs.parse_bts_csv(text)
    assert row["peak_jd"] == pytest.approx(2461205.91) and row["ra_deg"] == pytest.approx(30.610875, abs=1e-6)


def test_horizons_command_and_parser():
    assert horizons_client.command("433") == "'433;'" and horizons_client.command("(3200) Phaethon") == "'3200;'"
    assert horizons_client.command("2026 MV1") == "'DES=2026 MV1;'"
    res = "head\n$$SOE\n 2024-Dec-27 10:06:54.044     132.982789696   0.508209070      0.185      0.150\n$$EOE\ntail"
    (row,) = horizons_client.parse_ephemeris(res)
    assert row["ra_deg"] == 132.982789696 and row["dec_3sigma_arcsec"] == 0.15


@pytest.fixture
def neo_env(tmp_path):
    """3 exposures of one night; the NEO moves 0.01 deg/h in RA; MPC truth = its 3 positions."""
    conn = db.get_connection(tmp_path / "t.db"); db.init_schema(conn)
    cid = campaigns.ensure_campaign(conn, "reval-neo-x", TimeWindow.from_iso("2026-06-19T00:00", "2026-06-20T00:00"))["id"]
    obs, cands, jobs = [], [], []
    for k in range(3):
        mjd = 61210.30 + k * 0.01
        ra = 305.0 + 0.01 * k * 0.24
        jobs.append(conn.execute("INSERT INTO jobs (patch_id, ra, dec, night, filtercode, field, ccdid, qid, filefracday, irsa_frame_url, "
                                 "status, campaign_id, epoch_mid_mjd) VALUES ('p', 305, 4, '2026-06-19', 'zr', 1, 1, 1, ?, ?, 'detected', ?, ?)",
                                 (f"f{k}", f"u{k}", cid, mjd)).lastrowid)
        obs.append({"utc": "2026-06-19T07:12:00", "mjd": mjd, "ra_deg": ra, "dec_deg": 4.0, "mag": 19.5})
        cands.append(conn.execute("INSERT INTO candidates (job_id, patch_id, night, filtercode, ra, dec, diff_image_path, mag_auto, "
                                  "rb_score, rejection_reason, match_status) VALUES (?, 'p', '2026-06-19', 'zr', ?, 4.0, 'd', 19.6, 0.9, '', "
                                  "'known_asteroid')", (jobs[-1], ra + 0.4 / 3600)).lastrowid)
    tr = conn.execute("INSERT INTO tracklets (patch_id, filtercode, candidate_ids, campaign_id, night, kind, n, confidence) "
                      "VALUES ('p', 'zr', '[]', ?, '2026-06-19', 'intra_night', 3, 'high')", (cid,)).lastrowid
    db.add_tracklet_members(conn, tr, cands)
    conn.execute("INSERT INTO tracklet_scores (tracklet_id, neo_score, top_class) VALUES (?, 98.0, 'NEO')", (tr,))
    conn.commit()
    path = tmp_path / "truth.json"
    path.write_text(json.dumps({"object": "2026 X", "observations": obs}))
    return conn, cid, path, jobs, obs


def test_neo_recovered_in_a_tracklet_is_confirmed_and_one_night_makes_the_arc_not_applicable(neo_env):
    conn, cid, path, jobs, obs = neo_env
    r = R.assess_neo(conn, cid, path)
    by = {c["check"]: c["passed"] for c in r["checks"]}
    assert r["tier"] == "confirmed" and by["recovered"] and by["astrometry"] and by["digest2_neo"]
    assert by["cross_night_arc"] is None and by["trail_rate"] is None
    assert [round(c["value"]["mpc"], 2) for c in r["checks"] if c["check"] == "astrometry"] == [0.4]


def test_neo_astrometry_passes_on_the_jpl_orbit_when_the_published_positions_are_off(neo_env):
    conn, cid, path, jobs, obs = neo_env
    doc = json.loads(path.read_text())
    for o in doc["observations"]:
        o["dec_deg"] += 1.5 / 3600                                   # published positions 1.5" off (still inside the 3" match)
    path.write_text(json.dumps(doc))
    by = lambda r: {c["check"]: c for c in r["checks"]}
    assert by(R.assess_neo(conn, cid, path))["astrometry"]["passed"] is False
    jpl = {j: {"ra_deg": o["ra_deg"] + 0.3 / 3600, "dec_deg": o["dec_deg"]} for j, o in zip(jobs, obs)}
    a = by(R.assess_neo(conn, cid, path, jpl))["astrometry"]
    assert a["passed"] is True and a["value"]["jpl"] == pytest.approx(0.1, abs=0.02)


def test_a_tracklet_with_one_real_detection_is_not_the_objects_motion(neo_env):
    """Chance alignment (2026 KX, 2026-11-02): 1 real detection + 2 unrelated ones is not credited."""
    conn, cid, path, jobs, obs = neo_env
    conn.execute("DELETE FROM tracklet_members"); conn.execute("DELETE FROM tracklet_scores"); conn.execute("DELETE FROM tracklets")
    real = [r[0] for r in conn.execute("SELECT id FROM candidates ORDER BY id")]
    junk = [conn.execute("INSERT INTO candidates (job_id, patch_id, night, filtercode, ra, dec, diff_image_path, rejection_reason) "
                         "VALUES (?, 'p', '2026-06-19', 'zr', 300.0, 4.0, 'd', '')", (jobs[k],)).lastrowid for k in (1, 2)]
    tr = conn.execute("INSERT INTO tracklets (patch_id, filtercode, candidate_ids, campaign_id, night, kind, n, confidence) "
                      "VALUES ('p', 'zr', '[]', ?, '2026-06-19', 'intra_night', 3, 'high')", (cid,)).lastrowid
    db.add_tracklet_members(conn, tr, [real[0], *junk])
    conn.execute("INSERT INTO tracklet_scores (tracklet_id, neo_score, top_class) VALUES (?, 99.0, 'NEO')", (tr,))
    conn.commit()
    by = {c["check"]: c["passed"] for c in R.assess_neo(conn, cid, path)["checks"]}
    assert by["motion_detected"] is False and by["digest2_neo"] is False and by["tracklet_braai_tier"] is False


def test_sn_photometry_compares_only_the_peak_band(sn_env):
    conn, cid, jobs = sn_env
    conn.execute("UPDATE jobs SET filtercode = 'zg' WHERE id = ?", (jobs[0],))
    for j, m in zip(jobs, (15.0, 16.1, 16.2)):            # the g-band point is 1 mag brighter than the r peak
        _sn_cand(conn, j, 0.3, m)
    conn.commit()
    ph = lambda r: next(c for c in r["checks"] if c["check"] == "photometry_vs_peak")
    assert ph(R.assess_sn(conn, cid, 30.0, 32.0, "x", 16.0))["passed"] is False          # all bands mixed
    r = R.assess_sn(conn, cid, 30.0, 32.0, "x", 16.0, "r")
    assert ph(r)["passed"] is True and r["brightest_mag"] == 16.1


@pytest.mark.parametrize("trail_rate,credited", [(36.0, True), (90.0, False)])
def test_a_trail_counts_as_motion_only_if_its_rate_agrees(neo_env, trail_rate, credited):
    """The NEO moves ~35.9"/h; a trail measured at 90"/h is not this object's motion (review 2026-11-02)."""
    conn, cid, path, jobs, obs = neo_env
    conn.execute("DELETE FROM tracklet_members"); conn.execute("DELETE FROM tracklet_scores"); conn.execute("DELETE FROM tracklets")
    c0, ra, dec = conn.execute("SELECT id, ra, dec FROM candidates ORDER BY id").fetchone()
    tid = conn.execute("INSERT INTO trails (job_id, seed_candidate_id, ra, dec, length_px, rate_arcsec_h) VALUES (?, ?, ?, ?, 10, ?)",
                       (jobs[0], c0, ra, dec, trail_rate)).lastrowid
    conn.execute("INSERT INTO trail_members (trail_id, candidate_id) VALUES (?, ?)", (tid, c0))
    conn.commit()
    by = {c["check"]: c for c in R.assess_neo(conn, cid, path)["checks"]}
    assert by["motion_detected"]["passed"] is credited and by["trail_rate"]["passed"] is credited
