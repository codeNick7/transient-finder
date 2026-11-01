import pytest

from tests.scripts.conftest import MID_EXPOSURE_OFFSET_DAYS, insert_job, run_script


def _register_reference(conn, path, end_utc):
    return conn.execute("""INSERT INTO reference_images (field, ccdid, qid, filtercode, start_obs_utc,
                    end_obs_utc, url, path) VALUES (1, 1, 1, 'zr', '2018-01-01T00:00', ?, ?, ?)""",
                 (end_utc, f"https://x/{path}", path)).lastrowid


def _candidate(conn, job, epoch, reference_id):
    conn.execute("""INSERT INTO candidates (job_id, patch_id, night, filtercode, ra, dec,
                    diff_image_path, reference_image_id, epoch_mid_mjd)
                    VALUES (?, 'p1', 'n', 'zr', 0, 0, 'd', ?, ?)""", (job, reference_id, epoch))


def test_clean_campaign_exits_zero(temp_env, monkeypatch, capsys):
    conn = temp_env["conn"]
    ref = _register_reference(conn, "ref.fits", "2018-11-10T00:00:00")
    job = insert_job(conn, status="detected", obsmjd=60000.0)
    _candidate(conn, job, 60000.0 + MID_EXPOSURE_OFFSET_DAYS, ref)
    conn.commit()
    with pytest.raises(SystemExit) as exit_info:
        run_script("audit_campaign.py", "--campaign", "p1", monkeypatch=monkeypatch)
    assert exit_info.value.code == 0
    assert "[audit] CLEAN" in capsys.readouterr().out


def test_violation_exits_one_and_names_the_rule(temp_env, monkeypatch, capsys):
    conn = temp_env["conn"]
    job = insert_job(conn, status="detected", obsmjd=60000.0)
    _candidate(conn, job, 60000.0 + MID_EXPOSURE_OFFSET_DAYS, None)  # leave-one-out: no reference
    conn.commit()
    with pytest.raises(SystemExit) as exit_info:
        run_script("audit_campaign.py", "--all", monkeypatch=monkeypatch)
    out = capsys.readouterr().out
    assert exit_info.value.code == 1
    assert "FAIL template_not_pre_window_reference: 1" in out and "VIOLATIONS FOUND" in out


def test_job_without_campaign_makes_the_audit_fail(temp_env, monkeypatch, capsys):
    insert_job(temp_env["conn"], campaign_id=None)
    with pytest.raises(SystemExit) as exit_info:
        run_script("audit_campaign.py", "--all", monkeypatch=monkeypatch)
    assert exit_info.value.code == 1
    assert "belong to NO campaign" in capsys.readouterr().out
