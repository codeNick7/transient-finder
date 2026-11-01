import json
import math
from pathlib import Path

import pytest
from astropy.io import fits

from tests.component.synthetic import make_star_field_frame
from tests.scripts.conftest import NIGHT_MJDS, insert_job, run_script, write_reference


def _sep_arcsec(ra1, dec1, ra2, dec2):
    return math.hypot((ra1 - ra2) * math.cos(math.radians(dec2)), dec1 - dec2) * 3600.0


def test_detects_mover_each_night_and_marks_jobs_detected(synthetic_band, monkeypatch):
    conn = synthetic_band["conn"]
    run_script("process_band.py", "--patch-id", "p1", "--filtercode", "zr", monkeypatch=monkeypatch)

    for job_id, truth, mjd in zip(synthetic_band["job_ids"], synthetic_band["truths"], NIGHT_MJDS):
        job = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        assert job["status"] == "detected", job["error"]

        cands = conn.execute("SELECT * FROM candidates WHERE job_id = ?", (job_id,)).fetchall()
        assert cands, f"job {job_id}: no candidates written"
        nearest = min(_sep_arcsec(c["ra"], c["dec"], *truth) for c in cands)
        assert nearest < 10.0, f"job {job_id}: mover not recovered (nearest {nearest:.1f}\")"

        c = cands[0]
        assert c["obsmjd"] == mjd
        # mid-exposure from the header's own shutter times: OBSMJD + 1 s + 15 s (amendment T2)
        expected_mid = mjd + 16.0 / 86400
        assert job["epoch_mid_mjd"] == pytest.approx(expected_mid, abs=1e-8)
        assert job["epoch_source"] == "SHUTOPEN/SHUTCLSD"
        assert all(x["epoch_mid_mjd"] == job["epoch_mid_mjd"] for x in cands)
        for col in ("science_image_path", "template_image_path", "diff_image_path"):
            assert Path(c[col]).exists(), f"{col} points at a missing file"


def _add_garbage_frame(conn, tmp):
    bad = tmp / "garbage.fits"
    bad.write_text("<html>not a fits file</html>")  # what an HTTP-200 error page would leave
    return insert_job(conn, obsmjd=60003.0, night="2023-02-28", raw_fits_path=str(bad))


def test_unreadable_frame_is_marked_error_and_batch_continues(synthetic_band, monkeypatch):
    conn = synthetic_band["conn"]
    bad_job = _add_garbage_frame(conn, synthetic_band["tmp"])

    run_script("process_band.py", "--patch-id", "p1", "--filtercode", "zr", monkeypatch=monkeypatch)

    bad_row = conn.execute("SELECT status, error FROM jobs WHERE id = ?", (bad_job,)).fetchone()
    assert bad_row["status"] == "error"
    assert "SIMPLE" in bad_row["error"]  # astropy's real "not a FITS file" message, recorded
    statuses = [r[0] for r in conn.execute("SELECT status FROM jobs").fetchall()]
    assert "downloaded" not in statuses, "batch aborted before reaching every job"


def test_unreadable_frame_does_not_fail_the_good_jobs(synthetic_band, monkeypatch):
    conn = synthetic_band["conn"]
    _add_garbage_frame(conn, synthetic_band["tmp"])

    run_script("process_band.py", "--patch-id", "p1", "--filtercode", "zr", monkeypatch=monkeypatch)

    for job_id in synthetic_band["job_ids"]:
        assert conn.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()[0] == "detected"


def test_single_frame_band_is_processed_against_its_reference(temp_env, synthetic_band, monkeypatch):
    # With an IRSA reference a band needs no other science frames (amendment A4).
    conn = temp_env["conn"]
    write_reference(synthetic_band, filtercode="zg")
    lone = insert_job(conn, filtercode="zg", obsmjd=60000.5,
                      raw_fits_path=str(synthetic_band["tmp"] / "raw" / "p1" / "night0" / "sci_0.fits"))
    run_script("process_band.py", "--patch-id", "p1", "--filtercode", "zg", monkeypatch=monkeypatch)
    assert conn.execute("SELECT status FROM jobs WHERE id = ?", (lone,)).fetchone()[0] == "detected"


def test_single_frame_band_is_skipped_in_leave_one_out_mode(temp_env, synthetic_band, monkeypatch):
    conn = temp_env["conn"]
    lone = insert_job(conn, filtercode="zg", obsmjd=60000.5,
                      raw_fits_path=str(synthetic_band["tmp"] / "raw" / "p1" / "night0" / "sci_0.fits"))
    run_script("process_band.py", "--patch-id", "p1", "--filtercode", "zg", "--template", "leave-one-out",
               monkeypatch=monkeypatch)
    assert conn.execute("SELECT status FROM jobs WHERE id = ?", (lone,)).fetchone()[0] == "downloaded"
    assert conn.execute("SELECT COUNT(*) FROM candidates WHERE job_id = ?", (lone,)).fetchone()[0] == 0


ARGS = ["--patch-id", "p1", "--filtercode", "zr"]


def _process(monkeypatch, *extra):
    run_script("process_band.py", *ARGS, *extra, monkeypatch=monkeypatch)


def _mover_candidate(conn, job_id, truth):
    """The candidate of this job nearest the injected mover (a stable, real detection)."""
    rows = conn.execute("SELECT * FROM candidates WHERE job_id = ?", (job_id,)).fetchall()
    return min(rows, key=lambda c: _sep_arcsec(c["ra"], c["dec"], *truth))


def test_default_rerun_leaves_detected_jobs_untouched(synthetic_band, monkeypatch):
    # Review F4 (was a strict xfail): a plain re-run used to delete + re-insert every job,
    # wiping labels. Now only 'downloaded' jobs are processed by default.
    conn = synthetic_band["conn"]
    _process(monkeypatch)
    before = [tuple(r) for r in conn.execute("SELECT * FROM candidates ORDER BY id")]
    conn.execute("UPDATE candidates SET label='approved' WHERE id = ?", (before[0][0],))
    conn.commit()
    _process(monkeypatch)
    after = conn.execute("SELECT id, label FROM candidates ORDER BY id").fetchall()
    assert [r[0] for r in after] == [r[0] for r in before]
    assert after[0]["label"] == "approved"


def test_reprocess_is_refused_when_labels_depend_on_the_job(synthetic_band, monkeypatch, capsys):
    conn = synthetic_band["conn"]
    _process(monkeypatch)
    labeled = conn.execute("SELECT id FROM candidates ORDER BY id LIMIT 1").fetchone()[0]
    conn.execute("UPDATE candidates SET label='approved' WHERE id=?", (labeled,))
    conn.commit()
    labeled_job = conn.execute("SELECT job_id FROM candidates WHERE id=?", (labeled,)).fetchone()[0]
    job_ids_before = [r[0] for r in conn.execute(
        "SELECT id FROM candidates WHERE job_id=? ORDER BY id", (labeled_job,))]

    _process(monkeypatch, "--reprocess")

    assert f"job {labeled_job}: REFUSED reprocess" in capsys.readouterr().out
    assert conn.execute("SELECT label FROM candidates WHERE id=?", (labeled,)).fetchone()[0] == "approved"
    assert [r[0] for r in conn.execute(
        "SELECT id FROM candidates WHERE job_id=? ORDER BY id", (labeled_job,))] == job_ids_before


def test_reprocess_force_reattaches_label_and_crossref_by_position(synthetic_band, monkeypatch):
    conn = synthetic_band["conn"]
    _process(monkeypatch)
    job = synthetic_band["job_ids"][1]
    old = _mover_candidate(conn, job, synthetic_band["truths"][1])
    conn.execute("""UPDATE candidates SET label='approved', labeled_at='t0', rb_score=0.9,
                    skybot_match='X', skybot_sep_arcsec=1.0, match_status='known_asteroid',
                    crossref_epoch_mjd=epoch_mid_mjd, crossref_checked_at='t1' WHERE id=?""", (old["id"],))
    conn.commit()

    _process(monkeypatch, "--reprocess", "--force")

    assert conn.execute("SELECT COUNT(*) FROM candidates WHERE id=?", (old["id"],)).fetchone()[0] == 0
    new = conn.execute("SELECT * FROM candidates WHERE label IS NOT NULL").fetchall()
    assert len(new) == 1
    n = new[0]
    assert n["job_id"] == job and n["id"] != old["id"]
    assert ((n["x_image"] - old["x_image"]) ** 2 + (n["y_image"] - old["y_image"]) ** 2) ** 0.5 <= 1.5
    assert (n["label"], n["labeled_at"], n["skybot_match"], n["match_status"], n["crossref_checked_at"]) == \
        ("approved", "t0", "X", "known_asteroid", "t1")
    assert n["rb_score"] is None  # new cutout -> must be re-classified, never carried over


def test_label_with_no_detection_within_reattach_radius_is_reported_lost(synthetic_band, monkeypatch, capsys):
    conn = synthetic_band["conn"]
    _process(monkeypatch)
    job = synthetic_band["job_ids"][0]
    old = _mover_candidate(conn, job, synthetic_band["truths"][0])
    # move the labelled row 2 px away from any real detection: nothing within 1.5 px afterwards
    conn.execute("UPDATE candidates SET label='approved', x_image=x_image+2.0 WHERE id=?", (old["id"],))
    conn.commit()

    _process(monkeypatch, "--reprocess", "--force")

    assert conn.execute("SELECT COUNT(*) FROM candidates WHERE label IS NOT NULL").fetchone()[0] == 0
    assert f"re-attached 0/1 label/cross-ref row(s), lost [{old['id']}]" in capsys.readouterr().out


def test_reprocess_force_drops_dependent_tracklets_and_leaves_nothing_dangling(synthetic_band, monkeypatch, capsys):
    from transient_finder import db
    conn = synthetic_band["conn"]
    _process(monkeypatch)
    members = [_mover_candidate(conn, j, t)["id"]
               for j, t in zip(synthetic_band["job_ids"], synthetic_band["truths"])]
    tid = conn.execute("INSERT INTO tracklets (patch_id, filtercode, candidate_ids) VALUES ('p1','zr','[]')").lastrowid
    db.add_tracklet_members(conn, tid, members)
    conn.execute("INSERT INTO tracklet_scores (tracklet_id, worth_review) VALUES (?, 1)", (tid,))
    conn.commit()

    _process(monkeypatch, "--reprocess", "--force")

    out = capsys.readouterr().out
    assert f"dropped tracklets needing re-link: [{tid}]" in out
    for table, col in (("tracklets", "id"), ("tracklet_scores", "tracklet_id"), ("tracklet_members", "tracklet_id")):
        assert conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {col}=?", (tid,)).fetchone()[0] == 0
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_reprocess_without_dependencies_runs_without_force(synthetic_band, monkeypatch):
    conn = synthetic_band["conn"]
    _process(monkeypatch)
    before = {r[0] for r in conn.execute("SELECT id FROM candidates")}
    _process(monkeypatch, "--reprocess")
    after = {r[0] for r in conn.execute("SELECT id FROM candidates")}
    assert after and not (after & before)  # fully regenerated: nothing depended on the old rows


def test_failure_after_delete_rolls_back_and_keeps_old_candidates(synthetic_band, monkeypatch):
    from transient_finder.detection import sextractor
    conn = synthetic_band["conn"]
    _process(monkeypatch)
    before = [tuple(r) for r in conn.execute("SELECT * FROM candidates ORDER BY id")]

    real = sextractor.run_sextractor
    def broken(*a, **k):  # second row lacks a column -> fails mid-INSERT, after the DELETE
        table = real(*a, **k)
        rows = [dict(zip(table.colnames, r)) for r in table]
        del rows[1]["FLUX_AUTO"]
        return rows
    monkeypatch.setattr(sextractor, "run_sextractor", broken)
    _process(monkeypatch, "--reprocess")

    assert [tuple(r) for r in conn.execute("SELECT * FROM candidates ORDER BY id")] == before
    for job in synthetic_band["job_ids"]:
        row = conn.execute("SELECT status, error FROM jobs WHERE id=?", (job,)).fetchone()
        assert row["status"] == "detected" and "FLUX_AUTO" in row["error"]


def test_new_frame_template_uses_already_detected_frames(synthetic_band, monkeypatch):
    # leave-one-out mode only: there the other science frames ARE the template
    from transient_finder.detection import reference_template
    conn = synthetic_band["conn"]
    _process(monkeypatch, "--template", "leave-one-out")   # 3 frames now 'detected'
    new_job = _add_frame(synthetic_band, 60003.0, campaign_id=1)  # a new night arrives
    calls = []
    real = reference_template.build_reference_template
    monkeypatch.setattr(reference_template, "build_reference_template",
                        lambda paths, hdr: calls.append(len(paths)) or real(paths, hdr))
    _process(monkeypatch, "--template", "leave-one-out")
    assert calls == [3]  # only the new job processed, against all 3 detected frames
    assert conn.execute("SELECT status FROM jobs WHERE id=?", (new_job,)).fetchone()[0] == "detected"


def test_force_requires_reprocess(synthetic_band, monkeypatch):
    with pytest.raises(SystemExit):
        _process(monkeypatch, "--force")


def _add_frame(env, mjd, campaign_id, shutter=None):
    """shutter=(open_isot, close_isot) sets exact header shutter times for boundary tests."""
    hdu, _ = make_star_field_frame(mjd=mjd, t_days=0.5, seed=7)
    if shutter:
        hdu.header["SHUTOPEN"], hdu.header["SHUTCLSD"] = shutter
    path = env["tmp"] / f"extra_{mjd}_{shutter}.fits".replace(":", "")
    fits.writeto(path, hdu.data, header=hdu.header)
    return insert_job(env["conn"], obsmjd=mjd, night="x", raw_fits_path=str(path),
                      campaign_id=campaign_id, url=f"https://example.invalid/{path.name}")


def test_frame_outside_campaign_window_is_refused_not_processed(synthetic_band, monkeypatch):
    conn = synthetic_band["conn"]
    late = _add_frame(synthetic_band, 60010.0, campaign_id=1)  # 2023-03-07: after window end
    run_script("process_band.py", "--patch-id", "p1", "--filtercode", "zr", monkeypatch=monkeypatch)
    row = conn.execute("SELECT status, error FROM jobs WHERE id=?", (late,)).fetchone()
    assert row["status"] == "outside_window"
    assert "outside the campaign window" in row["error"]
    assert conn.execute("SELECT COUNT(*) FROM candidates WHERE job_id=?", (late,)).fetchone()[0] == 0


def test_frame_whose_mid_exposure_is_exactly_the_window_end_is_refused(synthetic_band, monkeypatch):
    # window end 2023-03-02T00:00 is EXCLUSIVE; exact shutter strings -> exact mid-exposure
    at_end = _add_frame(synthetic_band, 60004.0, 1,  # mid = 2023-03-02T00:00:00.000
                        ("2023-03-01T23:59:45.000", "2023-03-02T00:00:15.000"))
    just_before = _add_frame(synthetic_band, 60004.0, 1,  # mid = 2023-03-01T23:59:59.999
                             ("2023-03-01T23:59:44.999", "2023-03-02T00:00:14.999"))
    run_script("process_band.py", "--patch-id", "p1", "--filtercode", "zr", monkeypatch=monkeypatch)
    conn = synthetic_band["conn"]
    assert conn.execute("SELECT status FROM jobs WHERE id=?", (at_end,)).fetchone()[0] == "outside_window"
    assert conn.execute("SELECT status FROM jobs WHERE id=?", (just_before,)).fetchone()[0] == "detected"


def test_job_without_campaign_is_refused(synthetic_band, monkeypatch):
    orphan = _add_frame(synthetic_band, 60001.5, campaign_id=None)
    run_script("process_band.py", "--patch-id", "p1", "--filtercode", "zr", monkeypatch=monkeypatch)
    row = synthetic_band["conn"].execute("SELECT status, error FROM jobs WHERE id=?", (orphan,)).fetchone()
    assert row["status"] == "outside_window" and "no campaign" in row["error"]


def _frame_with(env, mjd, name, **header_changes):
    """A synthetic frame with specific header edits (value None deletes the key)."""
    hdu, _ = make_star_field_frame(mjd=mjd, t_days=0.5, seed=11)
    for k, v in header_changes.items():
        if v is None:
            del hdu.header[k]
        else:
            hdu.header[k] = v
    path = env["tmp"] / f"{name}.fits"
    fits.writeto(path, hdu.data, header=hdu.header)
    return insert_job(env["conn"], obsmjd=mjd, night=name, raw_fits_path=str(path),
                      url=f"https://example.invalid/{name}")


def test_missing_magzp_fails_that_job_by_name_without_silent_zero(synthetic_band, monkeypatch):
    # Review B2: MAGZP used to fall back to 0.0, shifting every magnitude by ~-26.
    conn = synthetic_band["conn"]
    job = _frame_with(synthetic_band, 60001.5, "nomagzp", MAGZP=None)
    _process(monkeypatch)
    row = conn.execute("SELECT status, error FROM jobs WHERE id=?", (job,)).fetchone()
    assert row["status"] == "error" and "MAGZP" in row["error"]
    assert conn.execute("SELECT COUNT(*) FROM candidates WHERE job_id=?", (job,)).fetchone()[0] == 0
    for good in synthetic_band["job_ids"]:  # the good frames are unaffected
        assert conn.execute("SELECT status FROM jobs WHERE id=?", (good,)).fetchone()[0] == "detected"


def test_ztf_fatal_bit_frame_is_rejected_and_never_used_as_reference(synthetic_band, monkeypatch):
    from transient_finder.detection import reference_template
    conn = synthetic_band["conn"]
    bad = _frame_with(synthetic_band, 60001.5, "nocal", INFOBITS=256)  # bit 8: no photometric calibration
    calls = []
    real = reference_template.build_reference_template
    monkeypatch.setattr(reference_template, "build_reference_template",
                        lambda paths, hdr: calls.append(sorted(str(x) for x in paths)) or real(paths, hdr))
    _process(monkeypatch, "--template", "leave-one-out")  # the mode where frames ARE references
    row = conn.execute("SELECT status, error FROM jobs WHERE id=?", (bad,)).fetchone()
    assert row["status"] == "rejected_quality" and "[8]" in row["error"]
    assert len(calls) == 3 and all(not any("nocal" in x for x in c) for c in calls)


def test_bit25_frame_is_used_for_astrometry_with_photometry_marked_unreliable(synthetic_band, monkeypatch):
    # user decision 2026-10-31; real job-22 INFOBITS value
    conn = synthetic_band["conn"]
    job = _frame_with(synthetic_band, 60001.5, "cloudy", INFOBITS=33554432)
    _process(monkeypatch)
    row = conn.execute("SELECT status, photometry_unreliable FROM jobs WHERE id=?", (job,)).fetchone()
    assert (row["status"], row["photometry_unreliable"]) == ("detected", 1)
    flags = {r[0] for r in conn.execute("SELECT photometry_unreliable FROM candidates WHERE job_id=?", (job,))}
    assert flags == {1}
    assert {r[0] for r in conn.execute("SELECT photometry_unreliable FROM candidates WHERE job_id=?",
                                       (synthetic_band["job_ids"][0],))} == {0}


def test_archive_only_bit26_frame_is_used_for_astrometry_with_photometry_marked_unreliable(synthetic_band, monkeypatch):
    # user decision 2026-10-31; real Phaethon job 30: header INFOBITS 0, archive bit 26 alone
    conn = synthetic_band["conn"]
    job = _frame_with(synthetic_band, 60001.5, "bit26", INFOBITS=0)
    conn.execute("UPDATE jobs SET archive_infobits = 67108864 WHERE id = ?", (job,)); conn.commit()
    _process(monkeypatch)
    row = conn.execute("SELECT status, photometry_unreliable FROM jobs WHERE id=?", (job,)).fetchone()
    assert (row["status"], row["photometry_unreliable"]) == ("detected", 1)
    assert {r[0] for r in conn.execute("SELECT photometry_unreliable FROM candidates WHERE job_id=?", (job,))} == {1}


def test_seeing_cut_uses_ztf_threshold_by_default_and_can_be_disabled(synthetic_band, monkeypatch):
    import yaml
    conn = synthetic_band["conn"]
    blurry = _frame_with(synthetic_band, 60001.5, "blurry", SEEING=5.43, INFOBITS=8)  # real job-20 values
    _process(monkeypatch)
    row = conn.execute("SELECT status, error FROM jobs WHERE id=?", (blurry,)).fetchone()
    assert row["status"] == "rejected_quality" and "seeing 5.43" in row["error"]

    cfg = yaml.safe_load(synthetic_band["config_path"].read_text())
    cfg["quality"]["max_seeing_arcsec"] = None
    synthetic_band["config_path"].write_text(yaml.safe_dump(cfg))
    blurry2 = _frame_with(synthetic_band, 60001.6, "blurry2", SEEING=5.43, INFOBITS=8)
    _process(monkeypatch)
    assert conn.execute("SELECT status FROM jobs WHERE id=?", (blurry2,)).fetchone()[0] == "detected"


def test_detected_frame_failing_the_gate_is_retired_only_with_reprocess(synthetic_band, monkeypatch, capsys):
    from astropy.io import fits as _fits
    conn = synthetic_band["conn"]
    _process(monkeypatch)
    victim = synthetic_band["job_ids"][2]
    path = conn.execute("SELECT raw_fits_path FROM jobs WHERE id=?", (victim,)).fetchone()[0]
    _fits.setval(path, "INFOBITS", value=256)  # ZTF later flags this epoch (bit 8: no photometric calibration)
    n_before = conn.execute("SELECT COUNT(*) FROM candidates WHERE job_id=?", (victim,)).fetchone()[0]

    _process(monkeypatch)  # default run: warn, exclude as reference, touch nothing
    assert "now FAILS the input gate" in capsys.readouterr().out
    assert conn.execute("SELECT COUNT(*) FROM candidates WHERE job_id=?", (victim,)).fetchone()[0] == n_before

    conn.execute("UPDATE candidates SET label='approved' WHERE id=(SELECT MIN(id) FROM candidates WHERE job_id=?)", (victim,))
    conn.commit()
    _process(monkeypatch, "--reprocess")  # labelled -> refused
    assert "REFUSED retiring" in capsys.readouterr().out
    assert conn.execute("SELECT status FROM jobs WHERE id=?", (victim,)).fetchone()[0] == "detected"

    _process(monkeypatch, "--reprocess", "--force")
    out = capsys.readouterr().out
    assert f"job {victim}: RETIRED as rejected_quality" in out and "labels lost [" in out
    assert conn.execute("SELECT status FROM jobs WHERE id=?", (victim,)).fetchone()[0] == "rejected_quality"
    assert conn.execute("SELECT COUNT(*) FROM candidates WHERE job_id=?", (victim,)).fetchone()[0] == 0


# ------------------------------------------------------------------ amendment A4: references

def test_stationary_transient_is_found_against_a_pre_window_reference_but_erased_by_leave_one_out(
        temp_env, monkeypatch):
    """Review F2 / amendment A4.4: a source present in EVERY frame of the window (e.g. a
    supernova) but absent from the pre-window reference. A leave-one-out template contains it
    and subtracts it away; the IRSA-style reference doesn't."""
    from tests.component.synthetic import inject_gaussian, make_wcs
    from tests.scripts.conftest import NIGHT_MJDS
    conn = temp_env["conn"]
    sx, sy = 60.0, 140.0  # pixel position of the stationary transient (0-indexed)
    for i, mjd in enumerate(NIGHT_MJDS):
        hdu, _ = make_star_field_frame(mjd=mjd, t_days=mjd - NIGHT_MJDS[0], seed=200 + i)
        inject_gaussian(hdu.data, sx, sy, amplitude=6000.0, sigma=2.0)
        path = temp_env["raw"] / f"sn_{i}.fits"
        path.parent.mkdir(parents=True, exist_ok=True)
        fits.writeto(path, hdu.data, header=hdu.header)
        insert_job(conn, obsmjd=mjd, night=f"n{i}", raw_fits_path=str(path), url=f"https://x/sn{i}")
    write_reference(temp_env)
    ny, nx = hdu.data.shape  # sky position via the frames' own WCS centre (shape/2)
    ra, dec = make_wcs(150.0, 10.0, crpix=[nx / 2, ny / 2]).wcs_pix2world(sx, sy, 0)

    injected_flux = 2 * math.pi * 6000.0 * 2.0 ** 2  # Gaussian amplitude 6000, sigma 2 px

    def recovered_fluxes():
        """Per night: FLUX_AUTO of a candidate within 3" of the transient, or 0 if none."""
        out = []
        for job in [r[0] for r in conn.execute("SELECT id FROM jobs ORDER BY id")]:
            hits = [c["flux_auto"] for c in conn.execute(
                "SELECT ra, dec, flux_auto FROM candidates WHERE job_id=?", (job,))
                if _sep_arcsec(c["ra"], c["dec"], float(ra), float(dec)) < 3.0]
            out.append(max(hits) if hits else 0.0)
        return out

    # measured 2026-10-31: leave-one-out keeps a 55-count residual on 1 of 3 nights (0.04%);
    # the pre-window reference recovers 150,730-150,955 of 150,796 injected on all 3 nights
    _process(monkeypatch, "--template", "leave-one-out")
    assert all(f < 0.01 * injected_flux for f in recovered_fluxes()), "leave-one-out kept the transient"
    _process(monkeypatch, "--reprocess")  # now against the pre-window reference
    assert all(abs(f - injected_flux) < 0.02 * injected_flux for f in recovered_fluxes())


def test_candidates_and_job_record_the_reference_and_the_audit_is_clean(synthetic_band, monkeypatch):
    from transient_finder import audit
    conn = synthetic_band["conn"]
    _process(monkeypatch)
    ref = conn.execute("SELECT * FROM reference_images").fetchone()
    assert ref["end_obs_utc"].startswith("2020-01-01") and ref["nframes"] == 16
    assert {r[0] for r in conn.execute("SELECT reference_image_id FROM candidates")} == {ref["id"]}
    assert {r[0] for r in conn.execute("SELECT reference_image_id FROM jobs")} == {ref["id"]}
    result = audit.audit_campaign(conn, 1, max_tle_age_days=3)
    assert all(not ids for ids in result.values()), result


@pytest.mark.parametrize("ref_kwargs, message", [
    ({"end_jd": 2460000.5}, "not before the campaign window start"),  # 2023-02-25: inside the window
    ({"status": 0}, "STATUS=0"),
])
def test_unusable_reference_is_refused_never_silently_used(synthetic_band, monkeypatch, ref_kwargs, message):
    conn = synthetic_band["conn"]
    write_reference(synthetic_band, **ref_kwargs)
    _process(monkeypatch)
    for job in synthetic_band["job_ids"]:
        row = conn.execute("SELECT status, error FROM jobs WHERE id=?", (job,)).fetchone()
        assert row["status"] == "no_valid_reference" and message in row["error"]
    assert conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 0


def _http_404(*a, **k):
    import requests
    resp = requests.Response()
    resp.status_code = 404
    raise requests.HTTPError("404 Client Error: Not Found", response=resp)   # what download_file really raises


def test_missing_reference_download_failure_is_no_valid_reference(synthetic_band, monkeypatch):
    from transient_finder.ingestion import irsa_client
    synthetic_band["reference_path"].unlink()
    monkeypatch.setattr(irsa_client, "download_file", _http_404)
    _process(monkeypatch)
    row = synthetic_band["conn"].execute("SELECT status, error FROM jobs WHERE id=?",
                                         (synthetic_band["job_ids"][0],)).fetchone()
    assert row["status"] == "no_valid_reference" and "HTTP 404" in row["error"]


def test_interrupted_reference_download_leaves_the_job_to_be_retried(synthetic_band, monkeypatch):
    """A connection reset is not 'no valid reference' (3 jobs were retired that way, 2026-11-01)."""
    import requests
    from transient_finder.ingestion import irsa_client
    ref = synthetic_band["reference_path"]
    saved = ref.read_bytes()
    ref.unlink()
    monkeypatch.setattr(irsa_client, "download_file",
                        lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("Connection reset by peer")))
    _process(monkeypatch)
    conn, job = synthetic_band["conn"], synthetic_band["job_ids"][0]
    row = conn.execute("SELECT status, error FROM jobs WHERE id=?", (job,)).fetchone()
    assert row["status"] == "downloaded" and "Connection reset" in row["error"]
    ref.write_bytes(saved)                                        # the network is back: the next run processes it
    _process(monkeypatch)
    assert conn.execute("SELECT status FROM jobs WHERE id=?", (job,)).fetchone()[0] == "detected"


def test_reprocess_retires_detected_job_whose_reference_is_now_invalid(synthetic_band, monkeypatch):
    conn = synthetic_band["conn"]
    _process(monkeypatch, "--template", "leave-one-out")   # legacy, in-window templates
    write_reference(synthetic_band, end_jd=2460000.5)      # only an in-window reference exists
    _process(monkeypatch, "--reprocess")                   # nothing depends on these rows
    for job in synthetic_band["job_ids"]:
        assert conn.execute("SELECT status FROM jobs WHERE id=?", (job,)).fetchone()[0] == "no_valid_reference"
    assert conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 0



BIG = dict(shape=(600, 600), n_stars=120)  # big enough that a masked strip leaves many stars


def _big_band(env, nan_rows_frac, nan_cols_frac):
    """3 nights of 600x600 frames + a reference with NaN edge strips (amendment A4 incident)."""
    import yaml
    from tests.scripts.conftest import NIGHT_MJDS
    cfg = yaml.safe_load(env["config_path"].read_text())
    cfg["detection"]["hotpants_timeout_s"] = 20  # a regression must fail fast, not hang the suite
    env["config_path"].write_text(yaml.safe_dump(cfg))
    jobs, truths = [], []
    for i, mjd in enumerate(NIGHT_MJDS):
        hdu, truth = make_star_field_frame(mjd=mjd, t_days=mjd - NIGHT_MJDS[0], seed=300 + i,
                                           mover_start_pix=(400.0, 420.0), **BIG)
        path = env["raw"] / f"big_{i}.fits"
        path.parent.mkdir(parents=True, exist_ok=True)
        fits.writeto(path, hdu.data, header=hdu.header)
        jobs.append(insert_job(env["conn"], obsmjd=mjd, night=f"b{i}", raw_fits_path=str(path),
                               url=f"https://x/big{i}"))
        truths.append(truth)
    write_reference(env, nan_rows_frac=nan_rows_frac, nan_cols_frac=nan_cols_frac, **BIG)
    return jobs, truths


def test_reference_with_nan_regions_does_not_hang_hotpants(temp_env, monkeypatch):
    """Amendment A4 incident (2026-10-31): NaN strips in the reprojected reference made HOTPANTS
    spin for 8 h on a real frame. This 15%/12% NaN pattern hangs HOTPANTS unmasked (verified);
    with invalid template pixels masked every frame must complete with the mover detected."""
    import numpy as np
    conn = temp_env["conn"]
    jobs, truths = _big_band(temp_env, 0.15, 0.12)

    _process(monkeypatch)

    for job, truth in zip(jobs, truths):
        row = conn.execute("SELECT status, error FROM jobs WHERE id=?", (job,)).fetchone()
        assert row["status"] == "detected", row["error"]
        cands = conn.execute("SELECT ra, dec, template_image_path FROM candidates WHERE job_id=?", (job,)).fetchall()
        assert cands, f"job {job}: no candidates"
        assert not np.isnan(fits.getdata(cands[0]["template_image_path"])).any()
        assert min(_sep_arcsec(c["ra"], c["dec"], *truth) for c in cands) < 10.0


def test_garbage_difference_image_is_refused_not_turned_into_candidates(synthetic_band, monkeypatch):
    """HOTPANTS can exit 0 yet write a garbage difference image (seen in a 2026-10-31 probe:
    valid-pixel sigma 1.3e7 DN). Simulated here by making 'HOTPANTS' write exactly that; the
    sanity check must mark the job 'error' and insert no candidates."""
    import numpy as np
    from transient_finder.detection import hotpants

    def garbage_hotpants(science_path, template_path, diff_path, **kwargs):
        rng = np.random.default_rng(0)
        shape = fits.getdata(science_path).shape
        fits.writeto(diff_path, rng.normal(0, 1.3e7, shape).astype(np.float32), overwrite=True)

    monkeypatch.setattr(hotpants, "run_hotpants", garbage_hotpants)
    conn = synthetic_band["conn"]
    _process(monkeypatch)
    for job in synthetic_band["job_ids"]:
        row = conn.execute("SELECT status, error FROM jobs WHERE id=?", (job,)).fetchone()
        assert row["status"] == "error" and "sanity check" in row["error"]
    assert conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 0


def test_archive_only_flags_are_honoured_at_processing(synthetic_band, monkeypatch):
    # real 2026-10-31 disagreements: header clean but archive bit 25 (jobs 35/39) -> photometry
    # unreliable; header bit 25 but archive adds a bit the header lacks -> refused. Bit 26 is now
    # tolerated (user decision 2026-10-31), so the archive-only refusal uses a still-undocumented bit 27.
    conn = synthetic_band["conn"]
    a = _frame_with(synthetic_band, 60001.5, "arch25", INFOBITS=0)
    b = _frame_with(synthetic_band, 60001.6, "arch27", INFOBITS=33554432)
    conn.execute("UPDATE jobs SET archive_infobits = 33554432 WHERE id = ?", (a,))
    conn.execute("UPDATE jobs SET archive_infobits = ? WHERE id = ?", (33554432 | (1 << 27), b))
    conn.commit()
    _process(monkeypatch)
    ra = conn.execute("SELECT status, photometry_unreliable FROM jobs WHERE id=?", (a,)).fetchone()
    assert tuple(ra) == ("detected", 1)
    rb = conn.execute("SELECT status, error FROM jobs WHERE id=?", (b,)).fetchone()
    assert rb["status"] == "rejected_quality" and "[27]" in rb["error"]
