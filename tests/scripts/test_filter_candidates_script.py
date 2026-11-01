"""filter_candidates.py on the REAL pipeline output of the synthetic band (process_band ->
HOTPANTS -> SExtractor): the injected mover survives, a ZTF mask bit on it is reported by name,
an unavailable mask leaves mask metrics NULL (never 'clean'), and --reapply-only re-uses stored
metrics without touching the images. The ZTF mask download is faked at the client boundary."""
import numpy as np
import yaml
from astropy.io import fits

from tests.scripts.conftest import run_script
from tests.scripts.test_process_band import ARGS, _mover_candidate
from transient_finder.ingestion import irsa_client


def _rename_to_ztf(env):
    """Real ZTF science files end in _sciimg.fits; the mask is looked for beside them."""
    conn = env["conn"]
    for job in env["job_ids"]:
        p = conn.execute("SELECT raw_fits_path FROM jobs WHERE id = ?", (job,)).fetchone()[0]
        new = p.replace(".fits", "_sciimg.fits")
        __import__("os").rename(p, new)
        conn.execute("UPDATE jobs SET raw_fits_path = ?, irsa_frame_url = ? WHERE id = ?",
                     (new, f"https://example.invalid/j{job}_sciimg.fits", job))
    conn.commit()


def _set_config(env, **filtering):
    cfg = dict(env["config"]); cfg["filtering"] = {**cfg["filtering"], **filtering}
    env["config_path"].write_text(yaml.safe_dump(cfg))


def test_filters_on_real_pipeline_output(synthetic_band, monkeypatch, capsys):
    env, conn = synthetic_band, synthetic_band["conn"]
    _rename_to_ztf(env)
    run_script("process_band.py", *ARGS, monkeypatch=monkeypatch)
    j0, j1, j2 = env["job_ids"]
    mover1 = _mover_candidate(conn, j1, env["truths"][1])

    def fake_download(url, dest, shape):
        if "j%d_" % j2 in url:
            raise OSError("HTTP 404")                     # job 2: mask unavailable
        mask = np.zeros(shape, dtype=np.int16)
        if "j%d_" % j1 in url:                             # job 1: satellite-track bit on the mover
            y, x = int(round(mover1["y_image"])) - 1, int(round(mover1["x_image"])) - 1
            mask[y - 1:y + 2, x - 1:x + 2] = 1
        fits.writeto(dest, mask, overwrite=True)

    monkeypatch.setattr(irsa_client, "download_mask", fake_download)
    _set_config(env, bright_star_radii=None)
    run_script("filter_candidates.py", "--campaign", "p1", monkeypatch=monkeypatch)
    out = capsys.readouterr().out

    mover0 = _mover_candidate(conn, j0, env["truths"][0])
    assert conn.execute("SELECT rejection_reason FROM candidates WHERE id = ?", (mover0["id"],)).fetchone()[0] == ""
    assert conn.execute("SELECT rejection_reason FROM candidates WHERE id = ?", (mover1["id"],)).fetchone()[0] == "bad_pixels;satellite_mask"  # bit 0 is in ZTF's 6141
    nulls = conn.execute("SELECT COUNT(*), SUM(m.mask_or IS NULL) FROM candidate_metrics m JOIN candidates c "
                         "ON c.id = m.candidate_id WHERE c.job_id = ?", (j2,)).fetchone()
    assert nulls[0] > 0 and nulls[0] == nulls[1]
    assert "ZTF mask unavailable" in out
    assert conn.execute("SELECT COUNT(*) FROM candidates WHERE rejection_reason IS NULL").fetchone()[0] == 0

    # --reapply-only: thresholds from stored metrics, no image I/O (the diff images are gone)
    for (p,) in conn.execute("SELECT DISTINCT diff_image_path FROM candidates"):
        __import__("os").remove(p)
    _set_config(env, bright_star_radii=None, min_snr=1e9)
    run_script("filter_candidates.py", "--campaign", "p1", "--reapply-only", monkeypatch=monkeypatch)
    reasons = {r[0] for r in conn.execute("SELECT rejection_reason FROM candidates")}
    assert all("low_snr" in r for r in reasons)


def test_non_ztf_file_name_never_gets_a_mask_path_derived_from_it(synthetic_band, monkeypatch, capsys):
    # guard: the mask path must never resolve to the science file itself
    env = synthetic_band
    run_script("process_band.py", *ARGS, monkeypatch=monkeypatch)
    calls = []
    monkeypatch.setattr(irsa_client, "download_mask", lambda *a: calls.append(a))
    _set_config(env, bright_star_radii=None)
    run_script("filter_candidates.py", "--campaign", "p1", monkeypatch=monkeypatch)
    assert calls == [] and "is not a ZTF _sciimg.fits file" in capsys.readouterr().out
    for job in env["job_ids"]:
        p = env["conn"].execute("SELECT raw_fits_path FROM jobs WHERE id = ?", (job,)).fetchone()[0]
        fits.getheader(p)["GAIN"]   # science file intact
