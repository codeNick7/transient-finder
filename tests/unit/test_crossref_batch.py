"""A7 batched cross-referencing: local nearest-neighbour matching (RA wrap safe), known_asteroid only
with position AND motion agreement, proximity alone = asteroid_nearby_unconfirmed, streak first,
and 'not_checked' (never 'unmatched') when a catalog was not queried for the frame."""
import numpy as np
import pytest

from transient_finder import campaigns, db
from transient_finder.crossref import batch as B
from transient_finder.timeline import TimeWindow

XCFG = {"gaia_radius_arcsec": 3, "known_object_match_radius_arcsec": 10, "motion_n_sigma": 5,
        "skybot_rate_frac_error": 0.01, "trail_max_angle_deg": 10, "trail_max_rate_frac": 0.25}


def test_nearest_is_wrap_safe_and_respects_the_radius():
    i, sep = B.nearest([359.9995, 10.0], [0.0, 0.0], [0.0003, 50.0], [0.0, 0.0], 5.0)
    assert i[0] == 0 and sep[0] == pytest.approx(2.88, abs=0.01)
    assert i[1] == -1 and np.isnan(sep[1])


def test_motion_agreement_tracklet_and_trail():
    ko = {"ra_rate_arcsec_h": 170.0, "dec_rate_arcsec_h": 70.0}
    good = {"kind": "tracklet", "vra": 170.5, "vdec": 69.6, "sigma_v": 1.9}
    bad = {"kind": "tracklet", "vra": 120.0, "vdec": 70.0, "sigma_v": 1.9}
    assert B.motion_agrees(good, ko, XCFG)[0] is True
    assert B.motion_agrees(bad, ko, XCFG)[0] is False
    pa = np.degrees(np.arctan2(170.0, 70.0)) % 180
    assert B.motion_agrees({"kind": "trail", "rate_arcsec_h": 190.0, "pa_deg_mod180": (pa + 180 + 3) % 180}, ko, XCFG)[0] is True
    assert B.motion_agrees({"kind": "trail", "rate_arcsec_h": 190.0, "pa_deg_mod180": (pa + 30) % 180}, ko, XCFG)[0] is False
    assert B.motion_agrees(None, ko, XCFG)[0] is None


@pytest.fixture
def frame(tmp_path):
    conn = db.get_connection(tmp_path / "t.db"); db.init_schema(conn)
    cid = campaigns.ensure_campaign(conn, "c", TimeWindow.from_iso("2021-01-04T00:00", "2021-01-05T00:00"))["id"]
    jid = conn.execute("INSERT INTO jobs (patch_id, ra, dec, night, filtercode, field, ccdid, qid, filefracday, irsa_frame_url, "
                       "status, campaign_id, epoch_mid_mjd, known_objects_queried_at) VALUES ('c', 0, 0, 'n', 'zr', 1, 1, 1, 'f', "
                       "'u', 'detected', ?, 59218.1, datetime('now'))", (cid,)).lastrowid
    conn.execute("INSERT INTO quadrant_star_queries (field, ccdid, qid, ra, dec, radius_deg, g_max, n_rows) VALUES (1,1,1,10,5,1,21,1)")
    conn.execute("INSERT INTO quadrant_stars (field, ccdid, qid, source_id, ra, dec, pmra, pmdec, g_mag) VALUES (1,1,1,'S1',10.10,5.0,0,0,15)")
    conn.execute("INSERT INTO known_objects (job_id, name, number, obj_type, ra, dec, v_mag, posunc_arcsec, ra_rate_arcsec_h, "
                 "dec_rate_arcsec_h, epoch_mid_mjd) VALUES (?, 'Ast', '1', 'MB', 10.0, 5.0, 18, 0.1, 50.0, 10.0, 59218.1)", (jid,))
    ids = {}
    for name, ra, dec, streak in [("ast_moving", 10.0 + 2 / 3600, 5.0, 0), ("ast_still", 10.0, 5.0 + 3 / 3600, 0),
                                  ("star", 10.10, 5.0, 0), ("lonely", 10.3, 5.3, 0), ("on_streak", 10.0, 5.0 - 2 / 3600, 1)]:
        ids[name] = conn.execute("INSERT INTO candidates (job_id, patch_id, night, filtercode, ra, dec, diff_image_path, epoch_mid_mjd, "
                                 "on_streak) VALUES (?, 'c', 'n', 'zr', ?, ?, 'd', 59218.1, ?)", (jid, ra, dec, streak)).lastrowid
    tid = conn.execute("INSERT INTO tracklets (patch_id, filtercode, candidate_ids, kind, ra_rate_arcsec_h, dec_rate_arcsec_h, "
                       "sigma_rate_arcsec_h) VALUES ('c', 'zr', '[]', 'intra_night', 50.3, 9.8, 1.9)").lastrowid
    db.add_tracklet_members(conn, tid, [ids["ast_moving"]])
    conn.commit()
    return conn, jid, ids


def test_statuses(frame):
    conn, jid, ids = frame
    counts = B.crossref_job(conn, conn.execute("SELECT * FROM jobs WHERE id = ?", (jid,)).fetchone(), XCFG, 21.0)
    st = {k: conn.execute("SELECT match_status FROM candidates WHERE id = ?", (v,)).fetchone()[0] for k, v in ids.items()}
    assert st == {"ast_moving": "known_asteroid", "ast_still": "asteroid_nearby_unconfirmed", "star": "known_star",
                  "lonely": "unmatched", "on_streak": "satellite_streak"}
    assert sum(counts.values()) == 5


def test_unqueried_catalog_gives_not_checked_never_unmatched(frame):
    conn, jid, ids = frame
    conn.execute("UPDATE jobs SET known_objects_queried_at = NULL WHERE id = ?", (jid,)); conn.commit()
    B.crossref_job(conn, conn.execute("SELECT * FROM jobs WHERE id = ?", (jid,)).fetchone(), XCFG, 21.0)
    row = conn.execute("SELECT match_status, match_detail FROM candidates WHERE id = ?", (ids["lonely"],)).fetchone()
    assert row["match_status"] == "not_checked" and "skybot" in row["match_detail"]


def test_trail_axis_comparison_wraps_at_180_degrees():
    # SkyBoT motion at PA 5 deg; a trail's axis measured as 178 deg is only 7 deg away (axes are mod 180)
    ko = {"ra_rate_arcsec_h": 200.0 * np.sin(np.radians(5.0)), "dec_rate_arcsec_h": 200.0 * np.cos(np.radians(5.0))}
    assert B.motion_agrees({"kind": "trail", "rate_arcsec_h": 200.0, "pa_deg_mod180": 178.0}, ko, XCFG)[0] is True
    assert B.motion_agrees({"kind": "trail", "rate_arcsec_h": 200.0, "pa_deg_mod180": 160.0}, ko, XCFG)[0] is False
