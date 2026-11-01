import shutil
import subprocess
from pathlib import Path

from astropy.io import ascii as astropy_ascii
from astropy.table import Table

from transient_finder.config import REPO_ROOT

SEXTRACTOR_CONFIG_DIR = REPO_ROOT / "config" / "sextractor"
SEXTRACTOR_CONFIG_FILE = SEXTRACTOR_CONFIG_DIR / "transient.sex"


def run_sextractor(
    image_path: Path,
    catalog_path: Path,
    *,
    gain: float,
    saturate: float,
    mag_zeropoint: float,
    seeing_fwhm: float,
    timeout_s: float = 300.0,
) -> Table:
    """Run SExtractor on image_path, writing an ASCII_HEAD catalog to catalog_path and
    returning it as an astropy Table. Per-frame instrument values (gain/saturation/zeropoint/
    seeing) come from the FITS header, not the vendored config file's placeholders."""
    sex_binary = shutil.which("sex")
    if sex_binary is None:
        raise RuntimeError("sex (SExtractor) not found on PATH — `brew install sextractor`")

    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sex_binary,
        str(image_path),
        "-c", str(SEXTRACTOR_CONFIG_FILE),
        "-CATALOG_NAME", str(catalog_path),
        "-GAIN", str(gain),
        "-SATUR_LEVEL", str(saturate),
        "-MAG_ZEROPOINT", str(mag_zeropoint),
        "-SEEING_FWHM", str(seeing_fwhm),
    ]
    try:
        subprocess.run(cmd, cwd=SEXTRACTOR_CONFIG_DIR, capture_output=True, check=True, text=True,
                       timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:  # child killed by subprocess.run before raising
        raise RuntimeError(f"SExtractor exceeded {timeout_s:.0f} s on {image_path.name} and was killed") from exc

    return astropy_ascii.read(catalog_path, format="sextractor")
