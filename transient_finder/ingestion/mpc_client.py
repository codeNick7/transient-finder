"""Minor Planet Center Observations API (https://data.minorplanetcenter.net/api/get-obs): the
published, MPC-accepted astrometry of an object. Used as ground truth (amendment A5) and to pick
objects that ZTF (obscode I41) itself reported, so public ZTF frames are known to contain them.

OBS80 is the fixed-column MPC 80-column format: columns 16-32 date (UTC, fractional day),
33-44 RA (h m s), 45-56 Dec (d m s), 66-70 magnitude, 71 band, 78-80 observatory code.
Lines with column 15 = 's'/'v'/'r' etc. are second lines of satellite/roving/radar records and
carry no optical position; only optical (C/A/B/blank...) lines with a valid date are parsed.
"""
import requests
from astropy.time import Time

from transient_finder.retry import retry_with_backoff

MPC_GET_OBS_URL = "https://data.minorplanetcenter.net/api/get-obs"
SECOND_LINE_CODES = set("svrRXx")


def parse_obs80(line: str) -> dict | None:
    """One OBS80 line -> {utc, mjd, ra_deg, dec_deg, mag, band, obscode, obs80}; None for lines
    without an optical position (second lines of two-line records, radar, blank)."""
    if len(line) < 80 or line[14] in SECOND_LINE_CODES:
        return None
    try:
        y, m, d = line[15:19], line[20:22], line[23:32]
        day = float(d)
        t = Time(Time(f"{y}-{m}-{int(day):02d}", scale="utc").mjd + (day - int(day)), format="mjd", scale="utc")
        rh, rm, rs = float(line[32:34]), float(line[35:37]), float(line[38:44])
        sign = -1.0 if line[44] == "-" else 1.0
        dd, dm, ds = float(line[45:47]), float(line[48:50]), float(line[51:56])
    except ValueError:
        return None
    mag = line[65:70].strip()
    return {
        "utc": t.isot,
        "mjd": round(t.mjd, 6),
        "ra_deg": round((rh + rm / 60.0 + rs / 3600.0) * 15.0, 6),
        "dec_deg": round(sign * (dd + dm / 60.0 + ds / 3600.0), 6),
        "mag": float(mag) if mag else None,
        "band": line[70].strip() or None,
        "obscode": line[77:80],
        "obs80": line,
    }


def get_obs80_lines(designation: str) -> list[str]:
    def _query():
        r = requests.get(MPC_GET_OBS_URL, json={"desigs": [designation], "output_format": ["OBS80"]}, timeout=60)
        r.raise_for_status()
        return r.json()

    data = retry_with_backoff(_query, exceptions=(requests.RequestException, ValueError))
    if not data:
        return []
    return (data[0].get("OBS80") or "").splitlines()


def get_observations(designation: str, obscode: str | None = None) -> list[dict]:
    """Parsed optical observations of the object, optionally only from one observatory."""
    obs = [o for o in map(parse_obs80, get_obs80_lines(designation)) if o is not None]
    return [o for o in obs if obscode is None or o["obscode"] == obscode]
