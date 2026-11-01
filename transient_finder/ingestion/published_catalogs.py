"""Published catalogues used to pick and check the re-validation targets (plan revalidation_2026-11-01):

- JPL SBDB query API: NEOs by first/last observation date and H (orbit class, PHA flag).
- ZTF Bright Transient Survey (BTS) explorer CSV: bright ZTF transients with peak time/mag
  (Fremling+2020, Perley+2020). Its 'type' column lags the classifications on TNS (measured
  2026-11-01: 4 of 47 BTS objects peaking in 2026-06 carry a type), so the type is read from TNS.
- Transient Name Server public object page: IAU name, coordinates, type, redshift, discovery
  date/mag, host. The page is parsed by its stable `field field-<name>` blocks.
"""
import csv
import io
import re
import time

import requests
from astropy.coordinates import SkyCoord
import astropy.units as u

from transient_finder.retry import retry_with_backoff

SBDB_QUERY_URL = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
BTS_EXPLORER_URL = "https://sites.astro.caltech.edu/ztf/bts/explorer.php"
TNS_OBJECT_URL = "https://www.wis-tns.org/object/{name}"
BTS_JD_OFFSET = 2458000.0          # BTS 'peakt' is JD - 2458000 (checked: 3205.91 -> 2026-06-13)
TNS_MIN_INTERVAL_S = 7.0           # public pages: x-rate-limit 10 per 60 s (measured 2026-11-01)


def _get(url, **kw):
    def _q():
        r = requests.get(url, timeout=90, **kw)
        r.raise_for_status()
        return r
    return retry_with_backoff(_q, exceptions=(requests.RequestException,))


def sbdb_neos(first_obs_from: str, last_obs_from: str, h_max: float) -> tuple[str, list[dict]]:
    fields = "pdes,full_name,first_obs,last_obs,H,class,pha,n_obs_used"
    params = {"fields": fields, "sb-group": "neo",
              "sb-cdata": '{"AND":["first_obs|GE|%s","last_obs|GE|%s","H|LE|%s"]}' % (first_obs_from, last_obs_from, h_max)}
    r = _get(SBDB_QUERY_URL, params=params)
    d = r.json()
    return r.url, [dict(zip(d["fields"], row)) for row in d.get("data", [])]


def parse_bts_csv(text: str) -> list[dict]:
    rows = list(csv.DictReader(io.StringIO(text.lstrip())))
    for x in rows:
        c = SkyCoord(x["RA"], x["Dec"], unit=(u.hourangle, u.deg))
        x["ra_deg"], x["dec_deg"] = round(c.ra.deg, 6), round(c.dec.deg, 6)
        x["peak_jd"] = float(x["peakt"]) + BTS_JD_OFFSET
        x["peakmag"] = float(x["peakmag"])
    return rows


def bts_transients(peak_from: str, peak_to: str) -> tuple[str, list[dict]]:
    params = {"format": "csv", "f": "s", "subsample": "all", "quality": "y", "purity": "y",
              "startpeakdate": peak_from, "endpeakdate": peak_to}
    r = _get(BTS_EXPLORER_URL, params=params)
    return r.url, parse_bts_csv(r.text)


_FIELD = re.compile(r'<div class="field field-([\w-]+)"><span class="name">[^<]*</span>(?:<b>)?<div class="value">(?:<b>)?([^<]*)')
_ALT = re.compile(r'<div class="alter-value">([-+\d.]+) ([-+\d.]+)</div>')


def parse_tns_page(html: str) -> dict:
    """{field-name: value} for every field block, plus ra_deg/dec_deg from the decimal line."""
    out = {k: v.strip() for k, v in _FIELD.findall(html)}
    m = _ALT.search(html)
    if m:
        out["ra_deg"], out["dec_deg"] = float(m.group(1)), float(m.group(2))
    return out


_last_tns = [0.0]


def tns_object(iau_name: str) -> tuple[str, dict]:
    """iau_name like 'SN2026ovz' or '2026ovz'."""
    name = re.sub(r"^(SN|AT|TDE|FRB)\s*", "", iau_name)
    wait = TNS_MIN_INTERVAL_S - (time.time() - _last_tns[0])
    if wait > 0:
        time.sleep(wait)
    url = TNS_OBJECT_URL.format(name=name)
    r = _get(url, headers={"User-Agent": "Mozilla/5.0 (transient-finder research)"})
    _last_tns[0] = time.time()
    return url, parse_tns_page(r.text)
