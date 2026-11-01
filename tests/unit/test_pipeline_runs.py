"""Per-frame drivers on synthetic frames: H5 measure_frame (merge + photometry + sky rate), S2-S4
streaks.run.run_job (store, flag on_streak, keep identification on re-detection), H4 split and
operational evaluation, and the A6 linking report."""
import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.time import Time

from tests.component.synthetic import make_wcs
from transient_finder import campaigns, db
from transient_finder.classification import finetune as F
from transient_finder.evaluation import measure
from transient_finder.filtering.calibration import trail_kernel
from transient_finder.streaks import run as SR
from transient_finder.timeline import TimeWindow
from transient_finder.trails import run as TR

TRAIL_CFG = {"corridor_seeing": 1.0, "gap_seeing": 1.5, "round_elong": 1.6, "max_angle_diff_deg": 20.0, "max_trail_px": 200.0,
             "aperture_fwhm": 2.0, "length_correction": 1.0, "exclude_reasons": []}


def _psf(sigma=1.3, half=12):
    yy, xx = np.indices((2 * half + 1,) * 2)
    p = np.exp(-((xx - half) ** 2 + (yy - half) ** 2) / (2 * sigma ** 2))
    return p / p.sum()


def _header(seeing=3.0):
    h = make_wcs(150.0, 10.0, [200, 200], cdelt=1.0 / 3600).to_header()
    h["SEEING"], h["PIXSCALE"], h["EXPTIME"], h["MAGZP"] = seeing, 1.0, 30.0, 25.0
    h["SHUTOPEN"], h["SHUTCLSD"] = "2021-01-04T02:00:00.000", "2021-01-04T02:00:30.000"
    return h


def test_measure_frame_merges_fragments_and_measures_flux_and_rate():
    psf = _psf()
    diff = np.random.default_rng(1).normal(0, 1.0, (400, 400)).astype(np.float32)
    k = trail_kernel(psf, 30.0, 0.0)
    h = k.shape[0] // 2
    diff[200 - h:200 + h + 1, 200 - h:200 + h + 1] += 3000.0 * k
    # two fragments of the 30-px horizontal trail as SExtractor would report them (FITS 1-indexed)
    a, b = 4.2, 1.3
    cands = [{"x_image": 194.0, "y_image": 201.0, "a_image": a, "b_image": b, "theta_image": 0.0},
             {"x_image": 208.5, "y_image": 201.0, "a_image": a, "b_image": b, "theta_image": 1.0}]
    out = TR.measure_frame(cands, [0], diff, _header(), psf, TRAIL_CFG)
    assert len(out) == 1 and sorted(out[0]["members"]) == [0, 1]
    assert out[0]["flux"] == pytest.approx(3000.0, rel=0.08)
    assert out[0]["rate_arcsec_h"] == pytest.approx(out[0]["length_arcsec"] / 30.0 * 3600.0)
    assert out[0]["mag"] == pytest.approx(25.0 - 2.5 * np.log10(out[0]["flux"]))


@pytest.fixture
def streak_frame(tmp_path):
    conn = db.get_connection(tmp_path / "t.db"); db.init_schema(conn)
    cid = campaigns.ensure_campaign(conn, "c", TimeWindow.from_iso("2021-01-04T00:00", "2021-01-05T00:00"))["id"]
    rng = np.random.default_rng(3)
    diff = rng.normal(0, 10.0, (800, 800)).astype(np.float32)
    yy, xx = np.indices(diff.shape)
    p0, u = np.array([50.0, 120.0]), np.array([650.0, 490.0]) / np.hypot(650.0, 490.0)
    t = np.clip((xx - p0[0]) * u[0] + (yy - p0[1]) * u[1], 0, np.hypot(650.0, 490.0))
    d = np.hypot(xx - p0[0] - t * u[0], yy - p0[1] - t * u[1])
    diff += (60.0 * np.exp(-d ** 2 / (2 * 1.3 ** 2))).astype(np.float32)
    sci, dif, msk = tmp_path / "s.fits", tmp_path / "d.fits", tmp_path / "m.fits"
    fits.writeto(sci, np.zeros_like(diff), header=_header(), overwrite=True)
    fits.writeto(dif, diff, overwrite=True)
    fits.writeto(msk, np.zeros(diff.shape, dtype=np.int16), overwrite=True)
    jid = conn.execute("INSERT INTO jobs (patch_id, ra, dec, night, filtercode, field, ccdid, qid, filefracday, irsa_frame_url, status, "
                       "campaign_id, epoch_mid_mjd, raw_fits_path, mask_path) VALUES ('c', 150, 10, 'n', 'zr', 1, 1, 1, 'f', 'u', "
                       "'detected', ?, 59218.08, ?, ?)", (cid, str(sci), str(msk))).lastrowid
    on = conn.execute("INSERT INTO candidates (job_id, patch_id, night, filtercode, x_image, y_image, ra, dec, diff_image_path) "
                      "VALUES (?, 'c', 'n', 'zr', ?, ?, 0, 0, ?)", (jid, 51 + u[0] * 300, 121 + u[1] * 300, str(dif))).lastrowid
    off = conn.execute("INSERT INTO candidates (job_id, patch_id, night, filtercode, x_image, y_image, ra, dec, diff_image_path) "
                       "VALUES (?, 'c', 'n', 'zr', 600, 100, 0, 0, ?)", (jid, str(dif))).lastrowid
    conn.commit()
    return conn, jid, on, off


def test_streak_run_stores_flags_and_keeps_identification_on_redetection(streak_frame):
    from transient_finder import config as C
    conn, jid, on, off = streak_frame
    cfg = C.load_config()["streaks"]
    job = conn.execute("SELECT * FROM jobs WHERE id = ?", (jid,)).fetchone()
    r = SR.run_job(conn, job, cfg)
    assert r["streaks"] == 1 and r["on_streak"] == 1
    flags = dict(conn.execute("SELECT id, on_streak FROM candidates"))
    assert flags == {on: 1, off: 0}
    s = conn.execute("SELECT * FROM streaks").fetchone()
    assert s["shutter_open_mjd"] == pytest.approx(Time("2021-01-04T02:00:00", scale="utc").mjd)
    conn.execute("UPDATE streaks SET ident_status = 'identified', identified_name = 'SAT X', user_label = 'confirmed'"); conn.commit()
    SR.run_job(conn, job, cfg)
    s2 = conn.execute("SELECT * FROM streaks").fetchone()
    assert s2["id"] != s["id"] and (s2["identified_name"], s2["user_label"]) == ("SAT X", "confirmed")


def test_finetune_split_is_by_frame_deterministic_and_disjoint():
    train, test = F.split_frames([5, 1, 9, 3, 7, 2], 3)
    assert train.isdisjoint(test) and train | test == {1, 2, 3, 5, 7, 9}
    assert test == {1, 5} and F.split_frames([5, 1, 9, 3, 7, 2], 3) == (train, test)


def test_operational_eval_compares_real_with_the_rest(tmp_path):
    conn = db.get_connection(tmp_path / "t.db"); db.init_schema(conn)
    jid = conn.execute("INSERT INTO jobs (patch_id, ra, dec, night, filtercode, field, ccdid, qid, filefracday, irsa_frame_url, status) "
                       "VALUES ('c', 0, 0, 'n', 'zr', 1, 1, 1, 'f', 'u', 'detected')").lastrowid
    for i in range(3):
        conn.execute("INSERT INTO candidates (job_id, patch_id, night, filtercode, x_image, y_image, ra, dec, diff_image_path, auto_label, "
                     "rejection_reason) VALUES (?, 'c', 'n', 'zr', ?, 0, 0, 0, 'd', 'real', 'low_snr')", (jid, 1.0))
    for i in range(10):
        conn.execute("INSERT INTO candidates (job_id, patch_id, night, filtercode, x_image, y_image, ra, dec, diff_image_path, "
                     "rejection_reason) VALUES (?, 'c', 'n', 'zr', ?, 0, 0, 0, 'd', '')", (jid, 0.0))
    conn.commit()
    r = F.operational_eval(conn, lambda X: X[:, 0], {jid}, lambda j, rows: np.array([[row["x_image"]] for row in rows]))
    assert (r["n_real"], r["n_rest"], r["auc"]) == (3, 10, 1.0)


def test_linking_report_counts_linkable_linked_and_unmatched(tmp_path):
    conn = db.get_connection(tmp_path / "t.db"); db.init_schema(conn)
    cid = campaigns.ensure_campaign(conn, "c", TimeWindow.from_iso("2021-01-04T00:00", "2021-01-05T00:00"))["id"]
    jid = conn.execute("INSERT INTO jobs (patch_id, ra, dec, night, filtercode, field, ccdid, qid, filefracday, irsa_frame_url, status, "
                       "campaign_id) VALUES ('c', 0, 0, 'n1', 'zr', 1, 1, 1, 'f', 'u', 'detected', ?)", (cid,)).lastrowid
    ids = [conn.execute("INSERT INTO candidates (job_id, patch_id, night, filtercode, ra, dec, diff_image_path, rejection_reason) "
                        "VALUES (?, 'c', 'n1', 'zr', 0, 0, 'd', '')", (jid,)).lastrowid for _ in range(7)]
    t1 = conn.execute("INSERT INTO tracklets (patch_id, filtercode, candidate_ids, campaign_id, night, kind) "
                      "VALUES ('c', 'zr', '[]', ?, 'n1', 'intra_night')", (cid,)).lastrowid
    db.add_tracklet_members(conn, t1, ids[:3])
    t2 = conn.execute("INSERT INTO tracklets (patch_id, filtercode, candidate_ids, campaign_id, night, kind) "
                      "VALUES ('c', 'zr', '[]', ?, 'n1', 'intra_night')", (cid,)).lastrowid
    db.add_tracklet_members(conn, t2, ids[4:7])
    conn.commit()
    r = measure.linking_report(conn, cid, {ids[0]: "A", ids[1]: "A", ids[2]: "A", ids[3]: "B"})
    assert r["linkable"] == 1 and r["linked_of_linkable"] == 1 and r["unmatched_tracklets"] == [t2]
    assert r["objects"]["A n1"]["tracklet"]["id"] == t1 and not r["objects"]["B n1"]["linkable"]
