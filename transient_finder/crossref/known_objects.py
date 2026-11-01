"""Known solar-system objects expected IN a frame (amendment A5.3): one SkyBoT cone per frame,
covering the whole quadrant, at the frame's mid-exposure epoch (timeline rule T3). These are the
real ground truth for detection recall, linking recall and automatic labels.

Verified live 2026-10-31: a 0.62 deg SkyBoT cone (a ZTF quadrant's half-diagonal) returns in ~9 s
with per-object V, posunc (arcsec), RA_rate/DEC_rate (arcsec/h).
"""
import sqlite3

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from astroquery.imcce import Skybot

from transient_finder.crossref import skybot_client  # noqa: F401  (sets the 30 s astroquery timeout)
from transient_finder.retry import retry_with_backoff

def frame_footprint(header: fits.Header) -> tuple[SkyCoord, float, WCS, tuple[int, int]]:
    """(centre, half-diagonal radius in deg, WCS, (nx, ny)) of a science frame."""
    wcs = WCS(header)
    nx, ny = int(header["NAXIS1"]), int(header["NAXIS2"])
    centre = wcs.pixel_to_world((nx - 1) / 2, (ny - 1) / 2)
    corner = wcs.pixel_to_world(0, 0)
    return centre, float(centre.separation(corner).deg), wcs, (nx, ny)


def objects_in_frame(table, wcs: WCS, shape: tuple[int, int], mag_limit: float | None) -> list[dict]:
    """Rows of a SkyBoT result that fall on the frame's pixels (and are no fainter than
    mag_limit, if given), with their 1-indexed FITS pixel position."""
    nx, ny = shape
    out = []
    for r in table:
        v = float(r["V"].value if hasattr(r["V"], "value") else r["V"])
        if mag_limit is not None and v > mag_limit:
            continue
        ra = float(r["RA"].to(u.deg).value if hasattr(r["RA"], "to") else r["RA"])
        dec = float(r["DEC"].to(u.deg).value if hasattr(r["DEC"], "to") else r["DEC"])
        x, y = wcs.world_to_pixel(SkyCoord(ra, dec, unit="deg"))
        x, y = float(x) + 1, float(y) + 1  # FITS 1-indexed, like SExtractor X_IMAGE/Y_IMAGE
        if not (1 <= x <= nx and 1 <= y <= ny):
            continue
        q = lambda col: float(r[col].value if hasattr(r[col], "value") else r[col])
        out.append({"name": str(r["Name"]), "number": str(r["Number"]), "obj_type": str(r["Type"]),
                    "ra": ra, "dec": dec, "v_mag": v, "posunc_arcsec": q("posunc"),
                    "ra_rate_arcsec_h": q("RA_rate"), "dec_rate_arcsec_h": q("DEC_rate"),
                    "x_image": x, "y_image": y})
    return out


def query_frame(header: fits.Header, epoch_mid_mjd: float, obscode: str, mag_limit: float | None) -> list[dict]:
    centre, radius_deg, wcs, shape = frame_footprint(header)
    epoch = Time(epoch_mid_mjd, format="mjd", scale="utc")

    def _query():
        try:
            return Skybot.cone_search(centre, radius_deg * u.deg, epoch, location=obscode)
        except RuntimeError as exc:  # older astroquery raised on an empty field
            if "No solar system object" in str(exc):
                return []
            raise

    table = retry_with_backoff(_query, exceptions=(Exception,))
    if table is None or len(table) == 0:
        return []
    return objects_in_frame(table, wcs, shape, mag_limit)


def store(conn: sqlite3.Connection, job_id: int, epoch_mid_mjd: float, objects: list[dict]) -> None:
    conn.execute("DELETE FROM known_objects WHERE job_id = ?", (job_id,))
    for o in objects:
        conn.execute(
            """INSERT INTO known_objects (job_id, name, number, obj_type, ra, dec, v_mag, posunc_arcsec,
                   ra_rate_arcsec_h, dec_rate_arcsec_h, x_image, y_image, epoch_mid_mjd)
               VALUES (:job_id, :name, :number, :obj_type, :ra, :dec, :v_mag, :posunc_arcsec,
                   :ra_rate_arcsec_h, :dec_rate_arcsec_h, :x_image, :y_image, :epoch)""",
            {**o, "job_id": job_id, "epoch": epoch_mid_mjd})
    conn.execute("UPDATE jobs SET known_objects_queried_at = datetime('now') WHERE id = ?", (job_id,))


def match_known_objects(known: list[sqlite3.Row], candidates: list[sqlite3.Row], radius_arcsec: float) -> list[dict]:
    """For each known object, the nearest candidate of the same frame and whether it is within
    radius_arcsec. Positions are compared at the same epoch (both at the frame's mid-exposure)."""
    if not candidates:
        return [{"known_id": k["id"], "name": k["name"], "candidate_id": None, "sep_arcsec": None,
                 "matched": False} for k in known]
    cand = SkyCoord([c["ra"] for c in candidates], [c["dec"] for c in candidates], unit="deg")
    out = []
    for k in known:
        seps = SkyCoord(k["ra"], k["dec"], unit="deg").separation(cand).arcsec
        i = int(np.argmin(seps))
        out.append({"known_id": k["id"], "name": k["name"], "candidate_id": candidates[i]["id"],
                    "sep_arcsec": float(seps[i]), "matched": bool(seps[i] <= radius_arcsec)})
    return out
