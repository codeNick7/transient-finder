"""Timeline audit (amendment T4): one deliberate violator per rule next to clean records; each
rule must flag exactly its violator and nothing clean."""
import pytest

from transient_finder import audit, campaigns, db
from transient_finder.timeline import TimelineViolation, TimeWindow

WINDOW = TimeWindow.from_iso("2021-01-04T00:00", "2021-01-18T00:00")
IN = WINDOW.start.mjd + 1.0          # 2021-01-05: inside
OUT = WINDOW.end.mjd + 0.5           # after the window


@pytest.fixture
def conn(tmp_path):
    c = db.get_connection(tmp_path / "a.db")
    db.init_schema(c)
    campaigns.ensure_campaign(c, "c", WINDOW)
    return c


def _job(conn, epoch, status="detected", campaign_id=1, url=None):
    cur = conn.execute(
        """INSERT INTO jobs (patch_id, ra, dec, night, filtercode, field, ccdid, qid, filefracday,
               irsa_frame_url, status, campaign_id, epoch_mid_mjd)
           VALUES ('c', 0, 0, 'n', 'zr', 1, 1, 1, 'f', ?, ?, ?, ?)""",
        (url or f"u{epoch}{status}{campaign_id}", status, campaign_id, epoch))
    return cur.lastrowid


def _cand(conn, job, epoch, *, ref=1, xref_epoch=None, checked=False, tle=None, tle_epoch=None):
    cur = conn.execute(
        """INSERT INTO candidates (job_id, patch_id, night, filtercode, ra, dec, diff_image_path,
               reference_image_id, epoch_mid_mjd, crossref_epoch_mjd, crossref_checked_at,
               tle_match, tle_epoch_mjd)
           VALUES (?, 'c', 'n', 'zr', 0, 0, 'd', ?, ?, ?, ?, ?, ?)""",
        (job, ref, epoch, xref_epoch, "now" if checked else None, tle, tle_epoch))
    return cur.lastrowid


def _register_reference(conn, path, end_utc):
    return conn.execute("""INSERT INTO reference_images (field, ccdid, qid, filtercode, start_obs_utc,
                    end_obs_utc, url, path) VALUES (1, 1, 1, 'zr', '2018-01-01T00:00', ?, ?, ?)""",
                        (end_utc, f"https://x/{path}", path)).lastrowid


def test_clean_campaign_has_no_violations(conn):
    ok_ref = _register_reference(conn, "ref_ok.fits", "2018-11-10T00:00:00")
    job = _job(conn, IN)
    _cand(conn, job, IN, ref=ok_ref, xref_epoch=IN, checked=True, tle="SAT", tle_epoch=IN - 1.0)
    conn.commit()
    result = audit.audit_campaign(conn, 1, max_tle_age_days=3)
    assert all(not ids for ids in result.values()), result


def test_each_rule_flags_exactly_its_violator(conn):
    ok_ref = _register_reference(conn, "ref_ok.fits", "2018-11-10T00:00:00")
    late_ref = _register_reference(conn, "ref_after_start.fits", "2021-08-25T00:00:00")  # real V13 case
    good_job = _job(conn, IN)
    late_job = _job(conn, OUT)
    no_epoch_job = _job(conn, None)
    _job(conn, None, status="pending")  # not yet processed: missing epoch is fine
    clean = _cand(conn, good_job, IN, ref=ok_ref, xref_epoch=IN, checked=True)
    mismatch = _cand(conn, good_job, IN + 0.01, ref=ok_ref)
    xref_wrong = _cand(conn, good_job, IN, ref=ok_ref, xref_epoch=IN - 16 / 86400, checked=True)  # OBSMJD-style
    tle_stale = _cand(conn, good_job, IN, ref=ok_ref, tle="RAVAN", tle_epoch=IN + 600)
    tle_unknown = _cand(conn, good_job, IN, ref=ok_ref, tle="RAVAN", tle_epoch=None)
    bad_template = _cand(conn, good_job, IN, ref=late_ref)
    loo_template = _cand(conn, good_job, IN, ref=None)  # leave-one-out: no reference at all
    conn.commit()

    r = audit.audit_campaign(conn, 1, max_tle_age_days=3)

    assert r["job_outside_window"] == [late_job]
    assert r["job_epoch_missing"] == [no_epoch_job]
    assert r["candidate_epoch_mismatch"] == [mismatch]
    assert r["crossref_epoch_mismatch"] == [xref_wrong]
    assert sorted(r["tle_match_invalid"]) == sorted([tle_stale, tle_unknown])
    assert sorted(r["template_not_pre_window_reference"]) == sorted([bad_template, loo_template])
    flagged = {i for ids in r.values() for i in ids}
    assert clean not in flagged


def test_job_exactly_at_window_end_is_outside(conn):
    job = _job(conn, WINDOW.end.mjd)
    conn.commit()
    assert audit.audit_campaign(conn, 1, 3)["job_outside_window"] == [job]


def test_jobs_without_campaign_are_reported(conn):
    orphan = _job(conn, IN, campaign_id=None)
    conn.commit()
    assert audit.jobs_without_campaign(conn) == [orphan]


def test_campaign_window_cannot_be_silently_changed(conn):
    with pytest.raises(TimelineViolation, match="already has window"):
        campaigns.ensure_campaign(conn, "c", TimeWindow.from_iso("2021-01-04T00:00", "2021-01-19T00:00"))
    campaigns.ensure_campaign(conn, "c", WINDOW, cone={"ra": 1.0, "dec": 2.0, "radius_arcsec": 3.0})
    campaigns.ensure_campaign(conn, "c", WINDOW, cone={"ra": 1.0, "dec": 2.0, "radius_arcsec": 3.0})
    import json
    assert json.loads(db.get_campaign(conn, "c")["region_json"]) == [{"ra": 1.0, "dec": 2.0, "radius_arcsec": 3.0}]
