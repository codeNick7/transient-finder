import math

import pytest
from astropy.io import fits

from transient_finder.detection.reference_images import (
    reference_download_url, reference_filename, template_noise,
)


def test_url_matches_the_pattern_verified_live():
    # HTTP 200, 40,970,880 bytes on 2026-10-30 (amendment V2)
    assert reference_download_url(415, 16, 1, "zi") == (
        "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/ref/000/field000415/zi/ccd16/q1/"
        "ztf_000415_zi_c16_q1_refimg.fits")
    assert reference_filename(1434, 13, 1, "zr") == "ztf_001434_zr_c13_q1_refimg.fits"


def test_template_noise_follows_the_derived_coadd_model():
    # real 415/zi reference values (NFRAMES 16, MEDSCL 1.175967, SATURATE 68559.891) and the
    # real science frame's GAIN 6.0 / READNOI 8.1 (job 29)
    h = fits.Header()
    h["NFRAMES"], h["MEDSCL"], h["SATURATE"] = 16, 1.175967, 68559.891
    t = template_noise(h, science_gain=6.0, science_readnoise=8.1)
    assert t["gain"] == pytest.approx(16 * 6.0 / 1.175967)
    assert t["readnoise"] == pytest.approx(8.1 * math.sqrt(16))
    assert t["saturate"] == pytest.approx(68559.891)


def _reference_job(tmp_path):
    from transient_finder import db
    conn = db.get_connection(tmp_path / "t.db"); db.init_schema(conn)
    jid = conn.execute("INSERT INTO jobs (patch_id, ra, dec, night, filtercode, field, ccdid, qid, filefracday, irsa_frame_url, status) "
                       "VALUES ('p', 0, 0, 'n', 'zr', 534, 14, 2, 'f', 'u', 'downloaded')").lastrowid
    return conn, conn.execute("SELECT * FROM jobs WHERE id = ?", (jid,)).fetchone()


@pytest.mark.parametrize("error,expected", [
    ("404", "NoValidReference"),                 # IRSA has no reference: permanent
    ("503", "ReferenceDownloadError"),           # server trouble: retry later
    ("reset", "ReferenceDownloadError"),         # 'Connection reset by peer' (measured 2026-11-01)
])
def test_reference_download_failures_are_transient_unless_the_reference_does_not_exist(tmp_path, monkeypatch, error, expected):
    import requests
    from transient_finder.detection import reference_images as ri
    from transient_finder.timeline import TimeWindow
    conn, job = _reference_job(tmp_path)

    def fail(url, path, validate=None):
        if error == "reset":
            raise requests.ConnectionError("Connection reset by peer")
        resp = requests.Response()
        resp.status_code = int(error)
        raise requests.HTTPError(f"{error} error", response=resp)

    monkeypatch.setattr(ri.irsa_client, "download_file", fail)
    with pytest.raises((ri.NoValidReference, ri.ReferenceDownloadError)) as e:
        ri.ensure_reference(conn, job, tmp_path, TimeWindow.from_iso("2026-07-01T00:00", "2026-07-05T00:00"))
    assert type(e.value).__name__ == expected
