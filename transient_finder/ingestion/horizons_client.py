"""JPL Horizons API: topocentric astrometric positions of a small body from its full orbit solution,
an astrometric reference independent of any single observation.

Why (measured 2026-11-01): for 2024 YR4 (a 10" trail) the MPC-published ZTF trail-end midpoint is
1.17" from the Horizons position at mid-exposure, while our trail centroid is 0.19" from it -
Horizons' own 3-sigma there is 0.19"/0.15". Single published observations can be off.
"""
import re

import requests

from transient_finder.retry import retry_with_backoff

HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"


def parse_ephemeris(result: str) -> list[dict]:
    """Rows between $$SOE and $$EOE of QUANTITIES='1,36' with ANG_FORMAT=DEG and a JD TLIST."""
    body = result[result.index("$$SOE") + 5:result.index("$$EOE")]
    out = []
    for line in body.strip().splitlines():
        parts = line.split()
        # 'YYYY-Mon-DD HH:MM:SS.fff [flags] RA DEC sRA sDEC' - the last four are numeric
        nums = parts[-4:]
        out.append({"utc": f"{parts[0]} {parts[1]}", "ra_deg": float(nums[0]), "dec_deg": float(nums[1]),
                    "ra_3sigma_arcsec": float(nums[2]) if nums[2] != "n.a." else None,
                    "dec_3sigma_arcsec": float(nums[3]) if nums[3] != "n.a." else None})
    return out


def command(designation: str) -> str:
    """'433' / '(3200) Phaethon' -> numbered-asteroid lookup '3200;'; '2026 MV1' -> 'DES=2026 MV1;'."""
    d = designation.strip()
    m = re.match(r"^\((\d+)\)", d) or re.match(r"^(\d+)$", d)
    return f"'{m.group(1)};'" if m else f"'DES={d};'"


def positions(designation: str, jds: list[float], site: str = "I41") -> list[dict]:
    """One row per JD (UT), in the given order (Horizons returns its rows sorted by time)."""
    order = sorted(range(len(jds)), key=lambda i: jds[i])
    jds_sorted = [jds[i] for i in order]
    params = {"format": "json", "COMMAND": command(designation), "EPHEM_TYPE": "OBSERVER",
              "CENTER": f"'{site}@399'", "TLIST": " ".join(f"'{jd:.9f}'" for jd in jds_sorted), "TLIST_TYPE": "JD",
              "TIME_TYPE": "UT", "QUANTITIES": "'1,36'", "ANG_FORMAT": "DEG", "EXTRA_PREC": "YES"}

    def _q():
        r = requests.get(HORIZONS_URL, params=params, timeout=90)
        r.raise_for_status()
        return r.json()

    data = retry_with_backoff(_q, exceptions=(requests.RequestException, ValueError))
    if "$$SOE" not in data.get("result", ""):
        raise ValueError(f"Horizons: no ephemeris for {designation!r}: {data.get('result', data)[:300]}")
    rows = parse_ephemeris(data["result"])
    if len(rows) != len(jds):
        raise ValueError(f"Horizons returned {len(rows)} rows for {len(jds)} times")
    out = [None] * len(jds)
    for i, row in zip(order, rows):
        out[i] = row
    return out


def parse_csv_ephemeris(result: str) -> list[dict]:
    """CSV_FORMAT=YES rows of QUANTITIES='1,3,9,23' (deg): utc, ra/dec, on-sky rates ("/h),
    apparent magnitude and solar elongation. Columns are found by their header names."""
    lines = result.splitlines()
    soe = lines.index("$$SOE")
    header = [h.strip() for h in lines[soe - 2].split(",")]
    idx = {name: i for i, name in enumerate(header)}
    pick = lambda row, key: row[next(i for n, i in idx.items() if n.startswith(key))].strip()
    num = lambda s: None if s in ("n.a.", "") else float(s)
    out = []
    for line in lines[soe + 1:lines.index("$$EOE")]:
        row = line.split(",")
        out.append({"utc": row[0].strip(), "ra_deg": num(pick(row, "R.A.")), "dec_deg": num(pick(row, "DEC")),
                    "ra_rate_arcsec_h": num(pick(row, "dRA*cosD")), "dec_rate_arcsec_h": num(pick(row, "d(DEC)/dt")),
                    "vmag": num(pick(row, "APmag")), "elong_deg": num(pick(row, "S-O-T"))})
    return out


def ephemeris_range(designation: str, start: str, stop: str, step: str = "1 d", site: str = "I41") -> list[dict]:
    """Ephemeris from start to stop ('YYYY-MM-DD HH:MM', UT) at the given step."""
    params = {"format": "json", "COMMAND": command(designation), "EPHEM_TYPE": "OBSERVER", "CENTER": f"'{site}@399'",
              "START_TIME": f"'{start}'", "STOP_TIME": f"'{stop}'", "STEP_SIZE": f"'{step}'", "QUANTITIES": "'1,3,9,23'",
              "ANG_FORMAT": "DEG", "CSV_FORMAT": "YES", "TIME_TYPE": "UT"}

    def _q():
        r = requests.get(HORIZONS_URL, params=params, timeout=90)
        r.raise_for_status()
        return r.json()

    data = retry_with_backoff(_q, exceptions=(requests.RequestException, ValueError))
    if "$$SOE" not in data.get("result", ""):
        raise ValueError(f"Horizons: no ephemeris for {designation!r}: {data.get('result', data)[:300]}")
    return parse_csv_ephemeris(data["result"])
