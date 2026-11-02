"""Input validation and frame-quality gate (amendment A3). Criteria are ZTF's OWN definitions,
not thresholds invented here:
- ZTF Explanatory Supplement §10.4: INFOBITS bit meanings; bits 2,6,7,8,10,12-20 are "fatal"
  (STATUS=0, image unusable).
- ZTF archive metadata / cautionary notes: bit 25 (value >= 33554432) = "image at this epoch is
  likely unusable (e.g., affected by clouds and/or moonlight)".
Seeing / limiting-magnitude cuts are project choices, configurable and disabled unless set.
"""
from pathlib import Path

from astropy.io import fits

ZTF_FATAL_BITS = (2, 6, 7, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20)
ZTF_BAD_DATA_BIT = 25
REJECT_BITS = ZTF_FATAL_BITS + (ZTF_BAD_DATA_BIT,)
# Bits whose meaning ZTF documents (Supplement §10.4: 0-21; archive metadata: 25). Any OTHER set
# bit is refused until its meaning is known - real case: Phaethon 2021-01-14 frames carry bit 26,
# defined in neither the Explanatory Supplement nor the cautionary notes (checked 2026-10-31).
DOCUMENTED_BITS = tuple(range(22)) + (ZTF_BAD_DATA_BIT,)
# Bit 26: undefined in the documents above, but set by ZTF archive metadata alongside (or
# instead of) bit 25. User decision 2026-10-31: optionally treated like bit 25 (astrometry
# only, photometry unreliable) "until we decide"; MPC accepted ZTF astrometry from such frames.
ZTF_UNDEFINED_BIT26 = 26

# Keys every science frame must carry for this pipeline to process it honestly: instrument
# values for HOTPANTS/SExtractor, the photometric zeropoint (no silent 0.0 fallback - review
# B2), the shutter times for the mid-exposure epoch (amendment T2), and the quality metadata.
REQUIRED_SCIENCE_KEYS = ("GAIN", "READNOI", "SATURATE", "MAGZP", "SEEING", "EXPTIME",
                         "SHUTOPEN", "SHUTCLSD", "INFOBITS")


class InvalidFrame(Exception):
    """A file that is not a usable science frame (not FITS, no 2-D image, missing keys)."""


def validate_science_file(path: Path) -> fits.Header:
    """Open the file as FITS and check it really is a 2-D science image with every required
    header key. Real failure this prevents (review B1): an HTTP-200 HTML error page saved as
    .fits, accepted as 'downloaded', which then failed every job in its band."""
    try:
        with fits.open(path, memmap=False) as hdul:
            header = hdul[0].header
            data = hdul[0].data
    except Exception as exc:
        raise InvalidFrame(f"{path.name}: not a readable FITS file ({exc})") from exc
    if data is None or data.ndim != 2:
        raise InvalidFrame(f"{path.name}: primary HDU is not a 2-D image")
    missing = [k for k in REQUIRED_SCIENCE_KEYS if k not in header]
    if missing:
        raise InvalidFrame(f"{path.name}: missing required header keyword(s) {missing}")
    return header


def photometry_unreliable(infobits: int) -> bool:
    """ZTF bit 25 is set from photometric-calibration metrics (zero point, its scatter, number
    of calibrator matches - ZTF cautionary notes); positions can still be good: MPC accepted ZTF
    astrometry of Phaethon from bit-25 frames (amendment A5). Bit 26 (undefined) is treated the
    same way: a frame carrying it is only ever used for astrometry."""
    return bool(int(infobits) & ((1 << ZTF_BAD_DATA_BIT) | (1 << ZTF_UNDEFINED_BIT26)))


def quality_problems(infobits: int, seeing_arcsec: float, maglim: float | None,
                     max_seeing_arcsec: float | None, min_maglim: float | None,
                     allow_bit25_for_astrometry: bool = False,
                     allow_bit26_for_astrometry: bool = False) -> list[str]:
    """Reasons this frame should not be used; empty list = usable. With
    allow_bit25_for_astrometry (user decision 2026-10-31) a frame whose only ZTF flag is bit 25
    is usable - its photometry is marked unreliable instead (photometry_unreliable). Likewise
    allow_bit26_for_astrometry for the undefined bit 26; any other undocumented bit is refused."""
    problems = []
    reject = ZTF_FATAL_BITS if allow_bit25_for_astrometry else REJECT_BITS
    bits = [b for b in reject if int(infobits) & (1 << b)]
    if bits:
        problems.append(f"INFOBITS={int(infobits)} has ZTF reject bit(s) {bits}"
                        + (" (25 = likely clouds/moonlight)" if ZTF_BAD_DATA_BIT in bits else ""))
    tolerated = DOCUMENTED_BITS + ((ZTF_UNDEFINED_BIT26,) if allow_bit26_for_astrometry else ())
    unknown = [b for b in range(32) if int(infobits) & (1 << b) and b not in tolerated]
    if unknown:
        problems.append(f"INFOBITS={int(infobits)} has undocumented bit(s) {unknown} - refused until "
                        f"their meaning is known")
    if max_seeing_arcsec is not None and seeing_arcsec > max_seeing_arcsec:
        problems.append(f"seeing {seeing_arcsec:.2f}\" > {max_seeing_arcsec}\"")
    if min_maglim is not None and maglim is not None and maglim < min_maglim:
        problems.append(f"MAGLIM {maglim:.2f} < {min_maglim}")
    return problems


def effective_infobits(header: fits.Header, archive_infobits: int | None) -> int:
    """Header INFOBITS OR the IRSA archive-metadata value: either source can raise a flag. Real
    disagreement (2026-10-31): Phaethon jobs 35/39 archive=bit 25, header=0; jobs 49-53
    archive=bits 25+26, header=bit 25 only - consistent with ZTF's note that bit 25 is assigned
    after archival analysis and headers do not reliably record it."""
    return int(header["INFOBITS"]) | int(archive_infobits or 0)


def metadata_quality_problems(frame: dict, quality_config: dict) -> list[str]:
    """quality_problems() for an IRSA search-metadata row (before download). Missing INFOBITS is
    not a rejection: the header check at processing time is authoritative."""
    if frame.get("infobits") in (None, ""):
        return []
    q = quality_config or {}
    return quality_problems(int(frame["infobits"]), float(frame.get("seeing") or 0.0),
                            float(frame["maglimit"]) if frame.get("maglimit") else None,
                            q.get("max_seeing_arcsec"), q.get("min_maglim"),
                            bool(q.get("allow_bit25_for_astrometry", False)), bool(q.get("allow_bit26_for_astrometry", False)))


def header_quality_problems(header: fits.Header, quality_config: dict, archive_infobits: int | None = None) -> list[str]:
    return quality_problems(effective_infobits(header, archive_infobits), float(header["SEEING"]), header.get("MAGLIM"),
                            quality_config.get("max_seeing_arcsec"), quality_config.get("min_maglim"),
                            bool(quality_config.get("allow_bit25_for_astrometry", False)),
                            bool(quality_config.get("allow_bit26_for_astrometry", False)))
