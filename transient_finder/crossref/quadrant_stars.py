"""Gaia DR3 stars per ZTF quadrant, queried once and cached (amendment H1 bright-star filter and
A7.1 one-Gaia-query-per-frame). Stored at the catalog epoch J2016.0; positions are propagated to
each frame's own mid-exposure epoch on use (timeline rule T3)."""
import sqlite3

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits

from transient_finder.crossref import gaia_client
from transient_finder.crossref.known_objects import frame_footprint

# ZTF re-pointings of one field differ by arcseconds; the cached circle is the frame's
# half-diagonal plus this margin, and is re-queried if a frame's footprint is not inside it.
FOOTPRINT_MARGIN_DEG = 0.02


def _cached_covers(cached: sqlite3.Row | None, centre: SkyCoord, radius_deg: float, g_max: float) -> bool:
    if cached is None or cached["g_max"] < g_max:
        return False
    sep = centre.separation(SkyCoord(cached["ra"], cached["dec"], unit="deg")).deg
    return sep + radius_deg <= cached["radius_deg"]


def ensure_quadrant_stars(conn: sqlite3.Connection, job: sqlite3.Row, header: fits.Header, g_max: float,
                          query=None) -> bool:
    """Make sure the frame's quadrant has cached stars covering its footprint to g_max. Returns True
    if a query was made. `query` defaults to gaia_client.stars_in_circle (injectable for tests)."""
    query = query or gaia_client.stars_in_circle
    key = (job["field"], job["ccdid"], job["qid"])
    centre, half_diag, _, _ = frame_footprint(header)
    cached = conn.execute("SELECT * FROM quadrant_star_queries WHERE field = ? AND ccdid = ? AND qid = ?", key).fetchone()
    if _cached_covers(cached, centre, half_diag, g_max):
        return False
    radius = half_diag + FOOTPRINT_MARGIN_DEG
    if cached is not None:  # widen to cover both the old circle and this frame
        old = SkyCoord(cached["ra"], cached["dec"], unit="deg")
        radius = max(radius, centre.separation(old).deg + cached["radius_deg"])
    rows = query(centre.ra.deg, centre.dec.deg, radius, g_max)
    conn.execute("DELETE FROM quadrant_stars WHERE field = ? AND ccdid = ? AND qid = ?", key)
    conn.executemany(
        "INSERT INTO quadrant_stars (field, ccdid, qid, source_id, ra, dec, pmra, pmdec, g_mag) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(*key, r["source_id"], r["ra"], r["dec"], r["pmra"], r["pmdec"], r["g_mag"]) for r in rows])
    conn.execute("INSERT OR REPLACE INTO quadrant_star_queries (field, ccdid, qid, ra, dec, radius_deg, g_max, n_rows) "
                 "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (*key, centre.ra.deg, centre.dec.deg, radius, g_max, len(rows)))
    conn.commit()
    return True


def stars_at_epoch(conn: sqlite3.Connection, job: sqlite3.Row, epoch_mjd: float, g_max: float | None = None) -> list[dict]:
    """The quadrant's cached stars (optionally only G <= g_max), propagated to epoch_mjd."""
    sql = "SELECT source_id, ra, dec, pmra, pmdec, g_mag FROM quadrant_stars WHERE field = ? AND ccdid = ? AND qid = ?"
    params = [job["field"], job["ccdid"], job["qid"]]
    if g_max is not None:
        sql += " AND g_mag <= ?"
        params.append(g_max)
    return gaia_client.propagate_to_epoch([dict(r) for r in conn.execute(sql, params)], epoch_mjd)


def nearest_dominant_star(cand_ra: np.ndarray, cand_dec: np.ndarray, stars: list[dict],
                          radius_for_g) -> tuple[np.ndarray, np.ndarray]:
    """For each candidate, the star that intrudes most into its exclusion zone: the star maximising
    radius_for_g(G) - separation. Returns (G, separation arcsec) arrays; NaN where no star has a
    zone (radius_for_g -> 0)."""
    n = len(cand_ra)
    best_g, best_sep, best_excess = np.full(n, np.nan), np.full(n, np.nan), np.full(n, -np.inf)
    if not stars or n == 0:
        return best_g, best_sep
    cands = SkyCoord(cand_ra, cand_dec, unit="deg")
    for s in stars:
        r = radius_for_g(s["g_mag"])
        if not r or r <= 0:
            continue
        sep = SkyCoord(s["ra_epoch"], s["dec_epoch"], unit="deg").separation(cands).arcsec
        excess = r - sep
        better = excess > best_excess
        best_excess[better], best_g[better], best_sep[better] = excess[better], s["g_mag"], sep[better]
    return best_g, best_sep
