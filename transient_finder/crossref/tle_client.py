import math
import time
from pathlib import Path

from astropy.time import Time
from skyfield.api import load, wgs84
from skyfield.iokit import Loader

from transient_finder.timeline import element_set_is_valid


def _angular_separation_arcmin(ra1_deg: float, dec1_deg: float, ra2_deg: float, dec2_deg: float) -> float:
    ra1, dec1, ra2, dec2 = map(math.radians, (ra1_deg, dec1_deg, ra2_deg, dec2_deg))
    cos_sep = math.sin(dec1) * math.sin(dec2) + math.cos(dec1) * math.cos(dec2) * math.cos(ra1 - ra2)
    cos_sep = max(-1.0, min(1.0, cos_sep))
    return math.degrees(math.acos(cos_sep)) * 60.0

# Classic TLE text format, not the JSON variant docs/research originally suggested — skyfield's
# own parse_tle_file() only understands the 2/3-line NORAD text format, confirmed by reading its
# source.
CELESTRAK_ACTIVE_URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=tle"


def get_active_satellites(cache_path: Path, min_refresh_hours: float, url: str = CELESTRAK_ACTIVE_URL) -> list:
    """Load active satellites, re-fetching from CelesTrak only if the cached file is missing or
    older than min_refresh_hours - CelesTrak's hard rate limit (docs/research §5: >1 request per
    window returns HTTP 403, >50 errors in 2h gets the IP firewalled) is enforced HERE, not just
    documented. Relies on skyfield's own Loader: reload=False makes it open the existing local
    file with zero network activity at all; reload=True forces a fresh download."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        age_hours = (time.time() - cache_path.stat().st_mtime) / 3600.0
        reload = age_hours >= min_refresh_hours
    else:
        reload = True

    loader = Loader(str(cache_path.parent))
    return loader.tle_file(url, reload=reload, filename=cache_path.name)


def element_set_epoch(sat) -> Time:
    return Time(sat.epoch.tt, format="jd", scale="tt")


def valid_element_sets(satellites: list, epoch_mjd: float, max_tle_age_days: float) -> list:
    """Only satellites whose element-set epoch is within max_tle_age_days of the observation
    (amendment T3). Empty list = a satellite check is NOT APPLICABLE at this epoch with this
    data - which must be reported as such, never as "no satellite there"."""
    obs = Time(epoch_mjd, format="mjd", scale="utc")
    return [s for s in satellites if element_set_is_valid(element_set_epoch(s), obs, max_tle_age_days)]


def match_satellites(
    ra: float,
    dec: float,
    epoch_mjd: float,
    satellites: list,
    radius_arcmin: float,
    observer_lat_deg: float,
    observer_lon_deg: float,
    observer_elevation_m: float,
    *,
    max_tle_age_days: float,
) -> list[dict]:
    """Propagate each TIME-VALID satellite to epoch_mjd (UTC, mid-exposure) from the observer
    site and check angular separation to (ra, dec). Element sets older/newer than
    max_tle_age_days relative to epoch_mjd are skipped (review F3: Oct-2026 elements had been used
    for Dec-2024 frames). Returns matches within radius_arcmin, sorted by separation, each with
    the element-set epoch used."""
    ts = load.timescale()
    t = ts.from_astropy(Time(epoch_mjd, format="mjd", scale="utc"))
    observer = wgs84.latlon(observer_lat_deg, observer_lon_deg, elevation_m=observer_elevation_m)

    results = []
    for sat in valid_element_sets(satellites, epoch_mjd, max_tle_age_days):
        topocentric = (sat - observer).at(t)
        sat_ra, sat_dec, _distance = topocentric.radec()
        sep_arcmin = _angular_separation_arcmin(ra, dec, sat_ra._degrees, sat_dec.degrees)
        if sep_arcmin <= radius_arcmin:
            results.append({"name": sat.name, "separation_arcmin": sep_arcmin,
                            "element_set_epoch_mjd": element_set_epoch(sat).utc.mjd})

    return sorted(results, key=lambda r: r["separation_arcmin"])
