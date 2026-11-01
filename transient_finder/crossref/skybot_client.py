import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astroquery.imcce import Skybot
from astroquery.imcce import conf as skybot_conf

from transient_finder.retry import retry_with_backoff

# Real finding (docs/plan Phase 6): astroquery.imcce's default conf.timeout is 300 SECONDS.
# Combined with our own retry_with_backoff (up to 3 attempts), one slow real server response
# could legitimately stall a batch run for ~15 minutes on a single candidate — confirmed live
# when a real batch run showed zero progress and near-zero CPU time for 10+ minutes straight.
# Not a bug in astroquery, but unacceptable for a tool meant to run unattended; capped here.
skybot_conf.timeout = 30


def cone_search(ra: float, dec: float, epoch_mjd: float, radius_arcsec: float, obscode: str) -> list[dict]:
    """Search SkyBoT for known asteroids/comets near (ra, dec) at epoch_mjd. radius_arcsec
    should be the WIDE search radius, not a strict match threshold — a real finding (docs/plan
    Phase 6, using 2024 YR4 as ground truth) is that a fast/close-approach NEO's true position
    can differ from SkyBoT's own ephemeris by ~250" (a real orbit-fit residual during close
    approach, not a bug) - too narrow a search here would silently miss real known objects.
    Returns results sorted by separation ascending. An empty list means "no known object
    found" (SkyBoT returns an empty table, not an exception, for a true no-match)."""
    coo = SkyCoord(ra, dec, unit="deg")
    epoch = Time(epoch_mjd, format="mjd", scale="utc")

    def _query():
        return Skybot.cone_search(coo, radius_arcsec * u.arcsec, epoch, location=obscode)

    table = retry_with_backoff(_query, exceptions=(Exception,))
    if table is None or len(table) == 0:
        return []

    results = [
        {
            "name": str(row["Name"]),
            "separation_arcsec": float(row["centerdist"].to(u.arcsec).value),
        }
        for row in table
    ]
    return sorted(results, key=lambda r: r["separation_arcsec"])
