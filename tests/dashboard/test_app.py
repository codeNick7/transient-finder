"""A8.6: the dashboard renders every tab without an exception on a realistic small campaign (FITS
files, a nightly tracklet and an arc, an identified streak, a stationary source, a review queue), and
its buttons write the labels they say."""
import json

import numpy as np
import pytest
import yaml
from astropy.io import fits
from streamlit.testing.v1 import AppTest

from tests.component.synthetic import make_wcs
from transient_finder import campaigns, db
from transient_finder.config import CONFIG_ENV_VAR, DEFAULT_CONFIG_PATH, REPO_ROOT
from transient_finder.timeline import TimeWindow

APP = str(REPO_ROOT / "dashboard" / "app.py")


def _fits(path, seed):
    w = make_wcs(150.0, 10.0, [150, 150], cdelt=1.012 / 3600)
    h = w.to_header()
    h["SEEING"], h["PIXSCALE"] = 3.0, 1.012
    fits.writeto(path, np.random.default_rng(seed).normal(100, 5, (300, 300)).astype(np.float32), header=h, overwrite=True)
    return str(path)


@pytest.fixture
def dash(tmp_path, monkeypatch):
    import streamlit as st
    st.cache_resource.clear()   # the app caches its config: a previous test's DB must not leak in
    st.cache_data.clear()
    cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    cfg["database"]["path"] = str(tmp_path / "d.db")
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv(CONFIG_ENV_VAR, str(tmp_path / "c.yaml"))
    conn = db.get_connection(tmp_path / "d.db"); db.init_schema(conn)
    cid = campaigns.ensure_campaign(conn, "camp", TimeWindow.from_iso("2021-01-04T00:00", "2021-01-06T00:00"))["id"]
    cands, jobs = [], []
    for k, (night, t) in enumerate([("2021-01-04", 59218.10), ("2021-01-04", 59218.11), ("2021-01-04", 59218.12), ("2021-01-05", 59219.10)]):
        sci, tmp, dif = (_fits(tmp_path / f"{n}{k}.fits", k) for n in ("s", "t", "d"))
        j = conn.execute("INSERT INTO jobs (patch_id, ra, dec, night, filtercode, field, ccdid, qid, filefracday, irsa_frame_url, status, "
                         "campaign_id, epoch_mid_mjd, raw_fits_path) VALUES ('camp', 150, 10, ?, 'zr', 1, 1, 1, ?, ?, 'detected', ?, ?, ?)",
                         (night, f"f{k}", f"u{k}", cid, t, sci)).lastrowid
        jobs.append(j)
        for n, (ra, stat) in enumerate([(150.0 + 0.001 * k, 0), (150.01, 1)]):
            cands.append(conn.execute(
                "INSERT INTO candidates (job_id, patch_id, night, filtercode, x_image, y_image, ra, dec, mag_auto, diff_image_path, "
                "science_image_path, template_image_path, epoch_mid_mjd, rb_score, rejection_reason, trail_candidate, match_status, "
                "auto_label, stationary, photometry_unreliable) VALUES (?, 'camp', ?, 'zr', 150, 150, ?, 10.0, 17.5, ?, ?, ?, ?, 0.9, '', 0, "
                "'unmatched', ?, ?, 0)", (j, night, ra, dif, sci, tmp, t, "real" if n == 0 else None, stat)).lastrowid)
    tr = conn.execute("INSERT INTO tracklets (patch_id, filtercode, candidate_ids, campaign_id, night, kind, n, ra_mid, dec_mid, "
                      "ra_rate_arcsec_h, dec_rate_arcsec_h, confidence, epoch_mid_mjd, n_frames) VALUES ('camp', 'zr', '[]', ?, "
                      "'2021-01-04', 'intra_night', 3, 150.001, 10.0, 180.0, 70.0, 'high', 59218.11, 3)", (cid,)).lastrowid
    db.add_tracklet_members(conn, tr, [cands[0], cands[2], cands[4]])
    conn.execute("INSERT INTO tracklet_scores (tracklet_id, neo_score, top_class) VALUES (?, 100.0, 'Int')", (tr,))
    arc = conn.execute("INSERT INTO tracklets (patch_id, filtercode, candidate_ids, campaign_id, night, kind, n, confidence) "
                       "VALUES ('camp', 'zr', '[]', ?, 'all', 'arc', 3, 'high')", (cid,)).lastrowid
    db.add_tracklet_members(conn, arc, [cands[0], cands[2], cands[4]])
    conn.execute("INSERT INTO tracklet_links (arc_id, tracklet_id, position) VALUES (?, ?, 0)", (arc, tr))
    conn.execute("INSERT INTO streaks (job_id, source, x0, y0, x1, y1, angle_deg, length_px, width_fwhm_px, ident_status, "
                 "identified_name, identified_norad, ident_offset_arcsec, ident_angle_diff_deg, pred_ra0, pred_dec0, pred_ra1, pred_dec1) "
                 "VALUES (?, 'both', 10, 20, 290, 280, 42.9, 382, 4, 'identified', 'IRIDIUM 39', 25042, 0.5, 0.2, 150.03, 9.97, 149.97, 10.03)",
                 (jobs[0],))
    conn.executemany("INSERT INTO review_queue (candidate_id, stratum, seed) VALUES (?, 'auto_real', 1)", [(c,) for c in cands[:2]])
    conn.commit()
    return conn, cands


def test_every_tab_renders_without_an_exception(dash):
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, [str(e) for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert "IRIDIUM 39" in text                       # satellites tab
    assert "stratum **auto_real**" in text            # review queue tab
    assert len(at.tabs) == 7


def test_approve_and_streak_confirm_buttons_write_labels(dash):
    conn, cands = dash
    at = AppTest.from_file(APP, default_timeout=120).run()
    next(b for b in at.button if b.key == f"q_a_{cands[0]}").click().run()
    assert conn.execute("SELECT label FROM candidates WHERE id = ?", (cands[0],)).fetchone()[0] == "approved"
    sat = next(b for b in at.button if b.key.startswith("sat_ok_"))
    sat.click().run()
    assert conn.execute("SELECT user_label FROM streaks").fetchone()[0] == "confirmed"


def test_revalidation_tab_shows_tiers_checks_and_frames(dash, caplog):
    """R4: a recovered object (red circle + diff cutout) and a frame where nothing was detected."""
    conn, cands = dash
    cid = conn.execute("SELECT id FROM campaigns").fetchone()[0]
    jobs = [r[0] for r in conn.execute("SELECT id FROM jobs ORDER BY id")]
    result = {"kind": "sn", "target": "SN2026tst", "tier": "confirmed", "score": 87.5, "frames": {"detected": 2},
              "nights_observable": ["2021-01-04"], "nights_recovered": ["2021-01-04"],
              "checks": [{"check": "recovered", "passed": True, "value": "1/2 frames", "rule": "r"},
                         {"check": "braai_real", "passed": False, "value": 0.2, "rule": "b"},
                         {"check": "photometry_vs_peak", "passed": None, "value": None, "rule": "p"}],
              "per_frame": [{"job_id": jobs[0], "candidate_id": cands[0], "sep_arcsec": 0.3},
                            {"job_id": jobs[1], "candidate_id": None, "sep_arcsec": None}]}
    pub = {"rank": 1, "iau_name": "SN2026tst", "ra_deg": 150.0, "dec_deg": 10.0, "type": "SN Ia", "redshift": "0.03",
           "bts_peak_mag": 16.2, "bts_peak_utc": "2021-01-04T00:00:00", "tns_url": "https://www.wis-tns.org/object/2026tst"}
    conn.execute("INSERT INTO revalidation_results (campaign_id, kind, target, tier, score, published_json, result_json) "
                 "VALUES (?, 'sn', 'SN2026tst', 'confirmed', 87.5, ?, ?)", (cid, json.dumps(pub), json.dumps(result)))
    conn.commit()
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, [str(e) for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert "SN2026tst" in text and "**confirmed** · score **87.5**" in text
    captions = " ".join(c.value for c in at.caption)
    assert "Score = % of applicable checks passed" in captions
    shown = [str(d.value) for d in at.dataframe]
    assert any("braai_real" in s and "FAIL" in s for s in shown)
    assert not [m.value for m in at.markdown if m.value.startswith("frame ")]      # both frame images rendered
    # no deprecated arguments, and every table column serialises to Arrow as is (user's server log, 2026-11-02)
    assert not [r.getMessage() for r in caplog.records
                if "use_container_width" in r.getMessage() or "Serialization of dataframe" in r.getMessage()]
