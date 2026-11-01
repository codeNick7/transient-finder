"""IRSA ZTF reference images as difference-imaging templates (amendment A4, user decision D7:
references must be built ENTIRELY before the campaign window starts).

Verified 2026-10-30 against a real reference (415/zi/c16/q1): headers carry MAGZP, SATURATE,
NFRAMES, MEDSCL, STATUS and JDSTART/JDEND (time span of the input frames) but NOT GAIN/READNOI/
SEEING; reference INFOBITS bits differ from science bits (ZTF Explanatory Supplement §10.5), so
STATUS (1 = usable) is the reference quality flag used here.
"""
import math
import sqlite3
from pathlib import Path

import requests
from astropy.io import fits
from astropy.time import Time

from transient_finder.ingestion import irsa_client
from transient_finder.timeline import TimelineViolation, TimeWindow, reference_is_valid

REQUIRED_REFERENCE_KEYS = ("MAGZP", "SATURATE", "NFRAMES", "MEDSCL", "STATUS", "JDSTART", "JDEND")


class NoValidReference(TimelineViolation):
    """No reference image usable for this frame under the campaign's timeline rule."""


class ReferenceDownloadError(Exception):
    """The reference exists (or may) but could not be fetched right now - connection reset,
    timeout, truncated transfer, server error. Transient: the job must be retried, never marked
    'no_valid_reference' (measured 2026-11-01: a network outage retired 3 jobs that way)."""


def reference_filename(field: int, ccdid: int, qid: int, filtercode: str) -> str:
    return f"ztf_{field:06d}_{filtercode}_c{ccdid:02d}_q{qid}_refimg.fits"


def reference_download_url(field: int, ccdid: int, qid: int, filtercode: str) -> str:
    """Pattern verified with HTTP 200 for 3 real references (amendment V2)."""
    ff = f"{field:06d}"
    return (f"https://irsa.ipac.caltech.edu/ibe/data/ztf/products/ref/{ff[:3]}/field{ff}/"
            f"{filtercode}/ccd{ccdid:02d}/q{qid}/{reference_filename(field, ccdid, qid, filtercode)}")


def validate_reference_file(path: Path) -> fits.Header:
    try:
        with fits.open(path, memmap=False) as hdul:
            header, data = hdul[0].header, hdul[0].data
    except Exception as exc:
        raise NoValidReference(f"{path.name}: not a readable FITS file ({exc})") from exc
    if data is None or data.ndim != 2:
        raise NoValidReference(f"{path.name}: not a 2-D image")
    missing = [k for k in REQUIRED_REFERENCE_KEYS if k not in header]
    if missing:
        raise NoValidReference(f"{path.name}: missing reference keyword(s) {missing}")
    if int(header["STATUS"]) != 1:
        raise NoValidReference(f"{path.name}: ZTF reference STATUS={header['STATUS']} (unusable)")
    return header


def reference_time_span(header: fits.Header) -> tuple[Time, Time]:
    return (Time(float(header["JDSTART"]), format="jd", scale="utc"),
            Time(float(header["JDEND"]), format="jd", scale="utc"))


def ensure_reference(conn: sqlite3.Connection, job: sqlite3.Row, raw_data_root: Path,
                     window: TimeWindow) -> tuple[int, Path, fits.Header]:
    """Return (reference_images.id, local path, header) of the reference for this job's
    (field, ccdid, qid, filtercode), downloading + registering it if needed. Raises
    NoValidReference if it doesn't exist, isn't usable, or was built from data reaching into or
    past the campaign window (D7)."""
    key = (int(job["field"]), int(job["ccdid"]), int(job["qid"]), job["filtercode"])
    url = reference_download_url(*key)
    path = Path(raw_data_root) / "references" / reference_filename(*key)
    if not path.exists():
        try:
            irsa_client.download_file(url, path)
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                raise NoValidReference(f"reference {path.name} does not exist at IRSA (HTTP 404)") from exc
            raise ReferenceDownloadError(f"reference {path.name} could not be downloaded: {exc}") from exc
        except (requests.RequestException, OSError) as exc:
            raise ReferenceDownloadError(f"reference {path.name} could not be downloaded: {exc}") from exc
    header = validate_reference_file(path)
    start, end = reference_time_span(header)
    if not reference_is_valid(end, window):
        raise NoValidReference(
            f"reference {path.name} includes data up to {end.isot}, not before the campaign "
            f"window start {window.start_iso} - refusing (a transient in the window could be "
            f"in its own reference)")
    conn.execute(
        """INSERT INTO reference_images (field, ccdid, qid, filtercode, start_obs_utc, end_obs_utc,
               nframes, url, path) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(url) DO UPDATE SET path = excluded.path""",
        (*key, start.isot, end.isot, int(header["NFRAMES"]), url, str(path)))
    ref_id = conn.execute("SELECT id FROM reference_images WHERE url = ?", (url,)).fetchone()[0]
    return ref_id, path, header


def template_noise(reference_header: fits.Header, science_gain: float, science_readnoise: float) -> dict:
    """HOTPANTS template noise model for an average of N throughput-scaled frames (amendment A4,
    DERIVED by error propagation, not a published ZTF value): each input frame has detector
    gain g [e-/DN] and read noise r [e-] and is multiplied by ~MEDSCL before averaging, so
    the co-add has effective gain N*g/MEDSCL and read noise r*sqrt(N) in electrons."""
    n = int(reference_header["NFRAMES"])
    scale = float(reference_header["MEDSCL"])
    return {
        "gain": n * science_gain / scale,
        "readnoise": science_readnoise * math.sqrt(n),
        "saturate": float(reference_header["SATURATE"]),
    }
