"""Batched cross-referencing (amendment A7): per frame, ONE SkyBoT query (known_objects, A5.3) and
ONE Gaia query per quadrant (quadrant_stars, H1), then purely local matching - no network call
per candidate (review B4: one failing per-candidate call aborted the batch; ~2.7 s SkyBoT and
~21 s Gaia per candidate made full runs impractical).

A7.2: `known_asteroid` needs position AND motion agreement; position alone is
`asteroid_nearby_unconfirmed`. Motion comes from the candidate's nightly tracklet (rate vector) or
its trail (rate and axis, 180-deg ambiguous). Tolerances are measured, not assumed: SkyBoT rates
agree with our tracklet rates to 0.2-1.1% (Phaethon, Philippina, 1999 XG134, 2026-10-31); trail
axes are good to 1.4 deg median / 7.3 deg p90 (H5 injection).
"""
import sqlite3

import numpy as np
from scipy.spatial import cKDTree

from transient_finder.crossref import quadrant_stars


def _unit(ra_deg, dec_deg):
    ra, dec = np.radians(np.asarray(ra_deg, float)), np.radians(np.asarray(dec_deg, float))
    return np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]


def nearest(cand_ra, cand_dec, ref_ra, ref_dec, radius_arcsec):
    """(index into refs or -1, separation arcsec) for each candidate within radius."""
    if len(ref_ra) == 0 or len(cand_ra) == 0:
        return np.full(len(cand_ra), -1), np.full(len(cand_ra), np.nan)
    tree = cKDTree(_unit(ref_ra, ref_dec))
    chord = 2 * np.sin(np.radians(radius_arcsec / 3600) / 2)
    d, i = tree.query(_unit(cand_ra, cand_dec), distance_upper_bound=chord)
    ok = np.isfinite(d)
    sep = np.where(ok, np.degrees(2 * np.arcsin(np.clip(d, 0, 2) / 2)) * 3600, np.nan)
    return np.where(ok, i, -1), sep


def motion_agrees(motion: dict | None, ko: sqlite3.Row, cfg: dict) -> tuple[bool | None, str]:
    """None = no motion measured for the candidate (cannot confirm)."""
    if motion is None or ko["ra_rate_arcsec_h"] is None:
        return None, "no motion measured"
    vs = np.array([ko["ra_rate_arcsec_h"], ko["dec_rate_arcsec_h"]])
    speed = float(np.hypot(*vs))
    if motion["kind"] == "tracklet":
        vo = np.array([motion["vra"], motion["vdec"]])
        tol = cfg["motion_n_sigma"] * np.hypot(motion["sigma_v"], cfg["skybot_rate_frac_error"] * speed)
        dv = float(np.hypot(*(vo - vs)))
        return bool(dv <= tol), f"tracklet |dv| {dv:.2f} <= {tol:.2f}\"/h" if dv <= tol else f"tracklet |dv| {dv:.2f} > {tol:.2f}\"/h"
    pa_s = np.degrees(np.arctan2(vs[0], vs[1])) % 180.0
    d = abs(pa_s - motion["pa_deg_mod180"]) % 180.0
    dang = min(d, 180.0 - d)
    rate_err = abs(motion["rate_arcsec_h"] - speed) / speed if speed > 0 else np.inf
    ok = bool(dang <= cfg["trail_max_angle_deg"] and rate_err <= cfg["trail_max_rate_frac"])
    return ok, f"trail axis diff {dang:.1f} deg, rate diff {100 * rate_err:.0f}%"


def candidate_motion(conn: sqlite3.Connection, job_id: int) -> dict[int, dict]:
    """Measured motion per candidate of a frame: nightly tracklet first, else trail."""
    out = {}
    for r in conn.execute("""SELECT m.candidate_id, t.ra_rate_arcsec_h, t.dec_rate_arcsec_h, t.sigma_rate_arcsec_h
                             FROM tracklet_members m JOIN tracklets t ON t.id = m.tracklet_id
                             JOIN candidates c ON c.id = m.candidate_id
                             WHERE c.job_id = ? AND t.kind = 'intra_night'""", (job_id,)):
        out[r[0]] = {"kind": "tracklet", "vra": r[1], "vdec": r[2], "sigma_v": r[3]}
    for r in conn.execute("""SELECT tm.candidate_id, t.rate_arcsec_h, t.pa_deg_mod180 FROM trail_members tm
                             JOIN trails t ON t.id = tm.trail_id WHERE t.job_id = ?""", (job_id,)):
        out.setdefault(r[0], {"kind": "trail", "rate_arcsec_h": r[1], "pa_deg_mod180": r[2]})
    return out


def crossref_job(conn: sqlite3.Connection, job: sqlite3.Row, xcfg: dict, gaia_g_max: float) -> dict:
    """Classify every candidate of a frame and store it; returns counts by status."""
    cands = conn.execute("SELECT id, ra, dec, epoch_mid_mjd, on_streak FROM candidates WHERE job_id = ?", (job["id"],)).fetchall()
    if not cands:
        return {}
    ra, dec = np.array([c["ra"] for c in cands]), np.array([c["dec"] for c in cands])
    epoch = job["epoch_mid_mjd"]
    stars_cached = conn.execute("SELECT 1 FROM quadrant_star_queries WHERE field=? AND ccdid=? AND qid=? AND g_max >= ?",
                                (job["field"], job["ccdid"], job["qid"], gaia_g_max)).fetchone() is not None
    sky_checked = job["known_objects_queried_at"] is not None
    if stars_cached:
        stars = quadrant_stars.stars_at_epoch(conn, job, epoch)
        si, ssep = nearest(ra, dec, [s["ra_epoch"] for s in stars], [s["dec_epoch"] for s in stars], xcfg["gaia_radius_arcsec"])
    else:
        stars, si, ssep = [], np.full(len(cands), -1), np.full(len(cands), np.nan)
    kos = conn.execute("SELECT * FROM known_objects WHERE job_id = ?", (job["id"],)).fetchall()
    ki, ksep = nearest(ra, dec, [k["ra"] for k in kos], [k["dec"] for k in kos], xcfg["known_object_match_radius_arcsec"])
    motion = candidate_motion(conn, job["id"])
    counts, updates = {}, []
    for n, c in enumerate(cands):
        skybot = (kos[ki[n]]["name"], float(ksep[n])) if ki[n] >= 0 else (None, None)
        gaia = (stars[si[n]]["source_id"], float(ssep[n])) if si[n] >= 0 else (None, None)
        detail = None
        if c["on_streak"] == 1:
            status = "satellite_streak"
        elif ki[n] >= 0:
            agree, detail = motion_agrees(motion.get(c["id"]), kos[ki[n]], xcfg)
            status = "known_asteroid" if agree else "asteroid_nearby_unconfirmed"
        elif si[n] >= 0:
            status = "known_star"
        elif not (sky_checked and stars_cached):
            status = "not_checked"            # a catalog was not queried for this frame: never 'unmatched'
            detail = "skybot not queried" if not sky_checked else "gaia not cached"
        else:
            status = "unmatched"
        counts[status] = counts.get(status, 0) + 1
        updates.append((skybot[0], skybot[1], gaia[0], gaia[1], status, detail, epoch, c["id"]))
    conn.executemany("""UPDATE candidates SET skybot_match = ?, skybot_sep_arcsec = ?, gaia_source_id = ?, gaia_sep_arcsec = ?,
                            match_status = ?, match_detail = ?, crossref_epoch_mjd = ?, crossref_checked_at = datetime('now')
                        WHERE id = ?""", updates)
    conn.commit()
    return counts
