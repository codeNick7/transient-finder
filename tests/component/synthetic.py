import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS


def make_wcs(ra0: float, dec0: float, crpix: list[float], cdelt: float = 0.0002778) -> WCS:
    w = WCS(naxis=2)
    w.wcs.crpix = crpix
    w.wcs.cdelt = [-cdelt, cdelt]
    w.wcs.crval = [ra0, dec0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


def inject_gaussian(data: np.ndarray, x0: float, y0: float, amplitude: float, sigma: float = 2.0) -> None:
    """In-place injection of a 2D Gaussian source centered at pixel (x0, y0)."""
    yy, xx = np.indices(data.shape)
    data += amplitude * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma**2))


def make_frame(
    shape: tuple[int, int],
    ra0: float,
    dec0: float,
    crpix: list[float],
    *,
    background: float = 100.0,
    noise_sigma: float = 5.0,
    gain: float = 5.0,
    readnoise: float = 8.0,
    saturate: float = 50000.0,
    seed: int | None = None,
) -> fits.PrimaryHDU:
    rng = np.random.default_rng(seed)
    data = rng.normal(background, noise_sigma, shape).astype(np.float32)
    wcs = make_wcs(ra0, dec0, crpix)
    header = wcs.to_header()
    header["GAIN"] = gain
    header["READNOI"] = readnoise
    header["SATURATE"] = saturate
    header["MAGZP"] = 25.0
    header["SEEING"] = 2.0
    header["INFOBITS"] = 0
    return fits.PrimaryHDU(data=data, header=header)


def make_star_field_frame(
    *,
    mjd: float,
    t_days: float,
    seed: int,
    ra0: float = 150.0,
    dec0: float = 10.0,
    shape: tuple[int, int] = (400, 400),
    mover_start_pix: tuple[float, float] = (130.0, 75.0),
    velocity_deg_per_day: float = 0.008,
    angle_deg: float = 30.0,
    n_stars: int = 60,
) -> tuple[fits.PrimaryHDU, tuple[float, float]]:
    """A frame HOTPANTS can actually fit: fixed static stars (same positions every call) plus one
    moving source whose true sky position at t_days is returned. 400x400 / 60 stars is the
    smallest size measured (2026-10-31) to give a SANE difference image: at 200x200 HOTPANTS's
    stamp/kernel layout leaves a garbage edge band (valid-pixel robust sigma ~2200 DN vs 5 DN
    science noise) that earlier tests never noticed because they only checked the mover."""
    wcs = make_wcs(ra0, dec0, crpix=[shape[1] / 2, shape[0] / 2])
    rng = np.random.default_rng(seed)
    data = rng.normal(100.0, 5.0, shape).astype(np.float32)

    star_rng = np.random.default_rng(42)  # fixed: stars must not move between frames
    for sx, sy in zip(star_rng.uniform(20, shape[1] - 20, n_stars),
                      star_rng.uniform(20, shape[0] - 20, n_stars)):
        inject_gaussian(data, sx, sy, amplitude=2500.0, sigma=2.0)

    start_ra, start_dec = wcs.wcs_pix2world(*mover_start_pix, 0)
    moving_ra = float(start_ra) + velocity_deg_per_day * t_days * np.cos(np.radians(angle_deg))
    moving_dec = float(start_dec) + velocity_deg_per_day * t_days * np.sin(np.radians(angle_deg))
    mx, my = wcs.wcs_world2pix(moving_ra, moving_dec, 0)
    inject_gaussian(data, float(mx), float(my), amplitude=9000.0, sigma=2.5)

    header = wcs.to_header()
    header["GAIN"] = 5.0
    header["READNOI"] = 8.0
    header["SATURATE"] = 50000.0
    header["MAGZP"] = 25.0
    header["SEEING"] = 2.0
    header["OBSMJD"] = mjd
    header["INFOBITS"] = 0  # ZTF quality flags: none set (amendment A3.3)
    # real ZTF headers carry the shutter times; OBSMJD is ~1 s before shutter open (amendment V14)
    header["EXPTIME"] = 30.0
    shutter_open = Time(mjd, format="mjd", scale="utc") + 1.0 * u.s
    header["SHUTOPEN"] = shutter_open.isot
    header["SHUTCLSD"] = (shutter_open + 30.0 * u.s).isot
    return fits.PrimaryHDU(data=data, header=header), (moving_ra, moving_dec)


def make_reference_frame(*, end_jd: float, seed: int = 999, nframes: int = 16, status: int = 1,
                         ra0: float = 150.0, dec0: float = 10.0, shape: tuple[int, int] = (400, 400),
                         n_stars: int = 60, extra_sources: list[tuple[float, float, float]] = (),
                         nan_rows_frac: float = 0.0, nan_cols_frac: float = 0.0,
                         star_sigma: float = 2.0) -> fits.PrimaryHDU:
    """An IRSA-style reference co-add of the SAME static star field as make_star_field_frame
    (same WCS, same star positions) with lower noise and NO moving/transient source, carrying
    the keywords real ZTF reference headers have (verified 2026-10-30 on 415/zi/c16/q1) - and,
    like them, no GAIN/READNOI/SEEING. extra_sources: (x, y, amplitude) to add (e.g. a host).
    star_sigma < 2.0 makes the reference sharper than the science frame, as real IRSA references
    are, so HOTPANTS needs a broad convolution kernel."""
    wcs = make_wcs(ra0, dec0, crpix=[shape[1] / 2, shape[0] / 2])
    rng = np.random.default_rng(seed)
    data = rng.normal(100.0, 5.0 / np.sqrt(nframes), shape).astype(np.float32)
    star_rng = np.random.default_rng(42)  # identical star positions to make_star_field_frame
    for sx, sy in zip(star_rng.uniform(20, shape[1] - 20, n_stars),
                      star_rng.uniform(20, shape[0] - 20, n_stars)):
        inject_gaussian(data, sx, sy, amplitude=2500.0 * (2.0 / star_sigma) ** 2, sigma=star_sigma)
    for x, y, amp in extra_sources:
        inject_gaussian(data, x, y, amplitude=amp, sigma=2.0)
    # NaN edge strips, as a real reference offset from the science pointing leaves after
    # reprojection (amendment A4 incident: 30%/25% here reproduces the HOTPANTS hang)
    data[: int(shape[0] * nan_rows_frac), :] = np.nan
    data[:, : int(shape[1] * nan_cols_frac)] = np.nan
    header = wcs.to_header()
    header["MAGZP"] = 25.0
    header["SATURATE"] = 60000.0
    header["NFRAMES"] = nframes
    header["MEDSCL"] = 1.18
    header["STATUS"] = status
    header["JDSTART"] = end_jd - 900.0
    header["JDEND"] = end_jd
    header["INFOBITS"] = 0
    return fits.PrimaryHDU(data=data, header=header)
