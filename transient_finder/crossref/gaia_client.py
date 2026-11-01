import contextlib
import math
import socket

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

from transient_finder.retry import retry_with_backoff

# astroquery's Gaia TAP client opens its sockets without a timeout: after a network drop a
# half-open connection waited forever (measured 2026-11-01: a 'stars' stage hung 4 h at 0 % CPU
# on an ESTABLISHED socket to gea.esac.esa.int). Every socket opened during a Gaia call gets this
# timeout, so a stalled read raises and retry_with_backoff retries.
GAIA_SOCKET_TIMEOUT_S = 120.0


@contextlib.contextmanager
def socket_timeout(seconds: float):
    old = socket.getdefaulttimeout()
    socket.setdefaulttimeout(seconds)
    try:
        yield
    finally:
        socket.setdefaulttimeout(old)


# Gaia DR3 astrometry is referenced to epoch J2016.0 (the gaia_source `ref_epoch` column).
GAIA_DR3_EPOCH = Time(2016.0, format="jyear", scale="tcb")
GAIA_COLUMNS = ("source_id", "ra", "dec", "pmra", "pmdec", "ref_epoch")


def propagate_to_epoch(rows: list[dict], epoch_mjd: float) -> list[dict]:
    """Move Gaia J2016.0 positions to the frame's epoch with each star's proper motion
    (amendment T3: catalog positions must be evaluated at the observation's own time). Linear in
    RA/Dec — accurate to well under 0.1" for |dt| of a decade at |Dec| < 80 deg, far below the 3"
    match radius. `pmra` is Gaia's pmra*cos(dec) in mas/yr. Stars without proper motion
    (2-parameter solutions) keep their J2016 position and are flagged pm_applied=False."""
    dt_years = (Time(epoch_mjd, format="mjd", scale="utc") - GAIA_DR3_EPOCH).to_value(u.year)
    out = []
    for r in rows:
        pmra, pmdec = r.get("pmra"), r.get("pmdec")
        has_pm = pmra is not None and pmdec is not None and not (math.isnan(pmra) or math.isnan(pmdec))
        ra, dec = r["ra"], r["dec"]
        if has_pm:
            dec = dec + pmdec * dt_years / 3.6e6
            ra = (ra + pmra * dt_years / 3.6e6 / math.cos(math.radians(r["dec"]))) % 360.0
        out.append({**r, "ra_epoch": ra, "dec_epoch": dec, "pm_applied": has_pm})
    return out


def query_radius_arcsec(radius_arcsec: float, epoch_mjd: float, max_pm_arcsec_per_yr: float) -> float:
    """Match radius widened by the farthest any star can have moved between J2016.0 and the
    frame epoch, plus 1" slack."""
    dt_years = abs((Time(epoch_mjd, format="mjd", scale="utc") - GAIA_DR3_EPOCH).to_value(u.year))
    return radius_arcsec + max_pm_arcsec_per_yr * dt_years + 1.0


def cone_search(ra: float, dec: float, radius_arcsec: float, epoch_mjd: float,
                max_pm_arcsec_per_yr: float) -> list[dict]:
    """Known static stars within radius_arcsec of (ra, dec) AT epoch_mjd. Queries a wider circle
    at the catalog epoch (query_radius_arcsec) so a star that has drifted into the match circle
    by epoch_mjd is still retrieved, then propagates and re-measures every separation. No row
    limit: a TOP-N cut is ordered by J2016 distance and could drop exactly the drifted star.
    Returns matches sorted by separation; empty list = no known star there at that time."""
    query_radius = query_radius_arcsec(radius_arcsec, epoch_mjd, max_pm_arcsec_per_yr) * u.arcsec
    coord = SkyCoord(ra=ra, dec=dec, unit="deg")

    from astroquery.gaia import Gaia  # lazy: importing it contacts the Gaia archive (~40 s measured)

    def _query():
        Gaia.ROW_LIMIT = -1
        with socket_timeout(GAIA_SOCKET_TIMEOUT_S):
            return Gaia.cone_search(coord, radius=query_radius, columns=GAIA_COLUMNS).get_results()

    table = retry_with_backoff(_query, exceptions=(Exception,))
    if table is None or len(table) == 0:
        return []

    rows = [
        {
            "source_id": str(row["source_id"]),
            "ra": float(row["ra"]),
            "dec": float(row["dec"]),
            "pmra": None if row["pmra"] is None or getattr(row["pmra"], "mask", False) else float(row["pmra"]),
            "pmdec": None if row["pmdec"] is None or getattr(row["pmdec"], "mask", False) else float(row["pmdec"]),
        }
        for row in table
    ]
    return match_at_epoch(ra, dec, radius_arcsec, epoch_mjd, rows)


def stars_in_circle(ra: float, dec: float, radius_deg: float, g_max: float) -> list[dict]:
    """Every Gaia DR3 source brighter than g_max inside a circle, at the CATALOG epoch (J2016.0),
    in one asynchronous ADQL query (amendment A7.1: one Gaia query per area, then local matching).
    Measured live 2026-10-31: a ZTF quadrant (0.63 deg) to G < 21 = ~9,000 rows in ~125 s."""
    query = (f"SELECT source_id, ra, dec, pmra, pmdec, phot_g_mean_mag FROM gaiadr3.gaia_source "
             f"WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {float(ra)}, {float(dec)}, "
             f"{float(radius_deg)})) AND phot_g_mean_mag < {float(g_max)}")
    from astroquery.gaia import Gaia  # lazy: importing it contacts the Gaia archive (~40 s measured)
    def _query():
        with socket_timeout(GAIA_SOCKET_TIMEOUT_S):
            return Gaia.launch_job_async(query).get_results()

    table = retry_with_backoff(_query, exceptions=(Exception,))
    value = lambda v: None if v is None or getattr(v, "mask", False) else float(v)
    return [{"source_id": str(r["source_id"]), "ra": float(r["ra"]), "dec": float(r["dec"]),
             "pmra": value(r["pmra"]), "pmdec": value(r["pmdec"]), "g_mag": value(r["phot_g_mean_mag"])}
            for r in table]


def match_at_epoch(ra: float, dec: float, radius_arcsec: float, epoch_mjd: float,
                   rows: list[dict]) -> list[dict]:
    target = SkyCoord(ra=ra, dec=dec, unit="deg")
    results = []
    for r in propagate_to_epoch(rows, epoch_mjd):
        sep = target.separation(SkyCoord(ra=r["ra_epoch"], dec=r["dec_epoch"], unit="deg")).to_value(u.arcsec)
        if sep <= radius_arcsec:
            results.append({"source_id": r["source_id"], "separation_arcsec": float(sep),
                            "pm_applied": r["pm_applied"]})
    return sorted(results, key=lambda m: m["separation_arcsec"])
