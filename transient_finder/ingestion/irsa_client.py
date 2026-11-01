import csv
import io
from pathlib import Path

import numpy as np
import requests
from astropy.io import fits

from transient_finder.quality import InvalidFrame, validate_science_file
from transient_finder.retry import retry_with_backoff

IRSA_METADATA_URL = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
IRSA_DATA_BASE_URL = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci"


def search_science_frames(ra: float, dec: float, start_date: str, end_date: str) -> list[dict]:
    """Query IRSA for ZTF science frames covering (ra, dec) within [start_date, end_date).
    Dates are 'YYYY-MM-DD'. Confirmed query syntax (docs/research §1)."""
    params = {
        "POS": f"{ra},{dec}",
        "ct": "csv",
        "WHERE": f"obsdate>'{start_date}' and obsdate<'{end_date}'",
    }

    def _query():
        resp = requests.get(IRSA_METADATA_URL, params=params, timeout=30)
        resp.raise_for_status()
        return resp.text

    text = retry_with_backoff(_query, exceptions=(requests.RequestException,))
    return list(csv.DictReader(io.StringIO(text)))


def frame_download_url(frame: dict) -> str:
    """Build the real FITS download URL from a frame's metadata fields. Pattern confirmed live
    (HTTP 200) against IRSA during planning — see docs/plan Phase 1."""
    filefracday = frame["filefracday"]
    yyyy = filefracday[0:4]
    mmdd = filefracday[4:8]
    fracday = filefracday[8:]
    field = int(frame["field"])
    ccdid = int(frame["ccdid"])
    qid = frame["qid"]
    filtercode = frame["filtercode"]
    filename = f"ztf_{filefracday}_{field:06d}_{filtercode}_c{ccdid:02d}_o_q{qid}_sciimg.fits"
    return f"{IRSA_DATA_BASE_URL}/{yyyy}/{mmdd}/{fracday}/{filename}"


def download_file(url: str, dest_path: Path, validate=None) -> None:
    """Stream url to dest_path via a .part file (retried on transient errors). If `validate` is
    given it is called on the .part file and must raise to reject it; a rejected download leaves
    nothing behind. Renamed into place only once complete and valid."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    def _download():
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)

    retry_with_backoff(_download, exceptions=(requests.RequestException, OSError))
    if validate is not None:
        try:
            validate(tmp_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
    tmp_path.rename(dest_path)


def download_frame(url: str, dest_path: Path) -> None:
    """Stream-download a FITS frame to dest_path, accepting it only if it validates as a real
    2-D science frame with every required header key (amendment A3.1 / review B1: an HTTP-200
    HTML error page used to be saved as .fits). A file already at dest_path is kept only if it
    validates; an invalid one (e.g. accepted before this check existed) is replaced. Raises
    InvalidFrame if the downloaded content is not a valid frame; nothing is left behind."""
    if dest_path.exists():
        try:
            validate_science_file(dest_path)
            return
        except InvalidFrame:
            dest_path.unlink()
    download_file(url, dest_path, validate=validate_science_file)


def mask_url(science_url: str) -> str:
    """ZTF bit-mask product beside a science frame (Explanatory Supplement §7.2 / §10.3: suffix
    _mskimg.fits; verified live 2026-10-31, HTTP 200)."""
    if not science_url.endswith("_sciimg.fits"):
        raise ValueError(f"not a ZTF science-image URL: {science_url}")
    return science_url[: -len("_sciimg.fits")] + "_mskimg.fits"


def validate_mask_file(path: Path, shape: tuple[int, int]) -> None:
    """A real ZTF mask: readable FITS, a 2-D INTEGER image of the science frame's shape."""
    try:
        with fits.open(path, memmap=False) as hdul:
            data = hdul[0].data
    except Exception as exc:
        raise InvalidFrame(f"{path.name}: not a readable FITS file ({exc})") from exc
    if data is None or data.ndim != 2 or tuple(data.shape) != tuple(shape):
        raise InvalidFrame(f"{path.name}: mask is not a 2-D image of shape {shape}")
    if not np.issubdtype(data.dtype, np.integer):
        raise InvalidFrame(f"{path.name}: mask is not an integer bit-mask ({data.dtype})")


def download_mask(science_url: str, dest_path: Path, shape: tuple[int, int]) -> None:
    """Download (or keep, if already valid) the frame's ZTF bit-mask; same rules as frames."""
    if dest_path.exists():
        try:
            validate_mask_file(dest_path, shape)
            return
        except InvalidFrame:
            dest_path.unlink()
    download_file(mask_url(science_url), dest_path, validate=lambda p: validate_mask_file(p, shape))
