"""Truth sets for measuring filters and classifiers (amendment H2/H3): which stored candidates are
real, independently of any filter or score.

- MPC truth (docs/validation/*_ground_truth.json): the target's own MPC-accepted ZTF astrometry.
  Each observation is moved to the candidate frame's mid-exposure epoch with the on-sky rate from
  its nearest same-night observation, so the time convention of the submission does not matter
  (Phaethon's MPC times are mid-exposure, YR4's shutter-open - amendment A5).
- Known objects (SkyBoT, table known_objects): every catalogued solar-system object on the frame.
  SkyBoT positions are only good to ~2-6" (A5 finding) and far worse for some fast NEOs (YR4:
  ~255"), so these are matched with a wider radius and reported separately.
"""
import json
import sqlite3
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord

from transient_finder import sky

MPC_MATCH_ARCSEC = 3.0         # ZTF's own known-object match radius (docs/research §5a)
KNOWN_OBJECT_MATCH_ARCSEC = 10.0
SAME_EXPOSURE_S = 60.0


def _rate_arcsec_per_h(obs: dict, all_obs: list[dict]) -> tuple[float, float]:
    """(dRA*cos(Dec), dDec) in arcsec/h from the nearest other observation of the same night."""
    others = [o for o in all_obs if o is not obs and o.get("utc", "")[:10] == obs.get("utc", "")[:10]] \
        or [o for o in all_obs if o is not obs and abs(o["mjd"] - obs["mjd"]) < 0.5]
    if not others:
        return 0.0, 0.0
    o = min(others, key=lambda x: abs(x["mjd"] - obs["mjd"]))
    dt_h = (o["mjd"] - obs["mjd"]) * 24.0
    dra = (o["ra_deg"] - obs["ra_deg"]) * np.cos(np.radians(obs["dec_deg"])) * 3600.0
    return dra / dt_h, (o["dec_deg"] - obs["dec_deg"]) * 3600.0 / dt_h


def mpc_observation_matches(conn: sqlite3.Connection, truth_path: Path, campaign_id: int,
                            radius_arcsec: float = MPC_MATCH_ARCSEC) -> tuple[str, list[dict]]:
    """(designation, one record per MPC observation): {obs, job_id (None: no detected frame of the
    campaign within SAME_EXPOSURE_S of it), candidate_id (None: no candidate within radius),
    sep_arcsec (nearest candidate, even beyond the radius; None if the frame has none nearby)}.
    Each observation is moved to the frame's mid-exposure with its same-night on-sky rate."""
    doc = json.loads(Path(truth_path).read_text())
    name = doc.get("object") or doc.get("designation")
    obs = doc["observations"]
    for o in obs:
        o.setdefault("utc", "")
    jobs = conn.execute("SELECT id, epoch_mid_mjd FROM jobs WHERE campaign_id = ? AND status = 'detected' "
                        "AND epoch_mid_mjd IS NOT NULL", (campaign_id,)).fetchall()
    out = []
    for o in obs:
        rec = {"obs": o, "job_id": None, "candidate_id": None, "sep_arcsec": None}
        out.append(rec)
        job = next((j for j in jobs if abs(j["epoch_mid_mjd"] - o["mjd"]) * 86400 < SAME_EXPOSURE_S), None)
        if job is None:
            continue
        rec["job_id"] = job["id"]
        ra_rate, dec_rate = _rate_arcsec_per_h(o, obs)
        dh = (job["epoch_mid_mjd"] - o["mjd"]) * 24.0
        dec = o["dec_deg"] + dec_rate * dh / 3600.0
        ra = o["ra_deg"] + ra_rate * dh / 3600.0 / np.cos(np.radians(o["dec_deg"]))
        rec.update(pred_ra=float(ra % 360.0), pred_dec=float(dec), rate_arcsec_h=float(np.hypot(ra_rate, dec_rate)))
        where, params = sky.box_sql(ra % 360.0, dec, radius_arcsec / 3600.0 * 2)
        cands = conn.execute(f"SELECT id, ra, dec FROM candidates WHERE job_id = ? AND {where}", [job["id"], *params]).fetchall()
        if not cands:
            continue
        sep = SkyCoord(ra, dec, unit="deg").separation(SkyCoord([c["ra"] for c in cands], [c["dec"] for c in cands], unit="deg")).arcsec
        i = int(np.argmin(sep))
        rec["sep_arcsec"] = float(sep[i])
        if sep[i] <= radius_arcsec:
            rec["candidate_id"] = cands[i]["id"]
    return name, out


def mpc_truth(conn: sqlite3.Connection, truth_path: Path, campaign_id: int,
              radius_arcsec: float = MPC_MATCH_ARCSEC) -> dict[int, str]:
    """{candidate_id: designation} for the candidate nearest each MPC observation (within radius),
    on the campaign's frame whose mid-exposure is within SAME_EXPOSURE_S of the observation. Two
    observations of one exposure (YR4's trail ends) give the same candidate once."""
    name, matches = mpc_observation_matches(conn, truth_path, campaign_id, radius_arcsec)
    return {m["candidate_id"]: name for m in matches if m["candidate_id"] is not None}


def known_object_truth(conn: sqlite3.Connection, campaign_id: int,
                       radius_arcsec: float = KNOWN_OBJECT_MATCH_ARCSEC) -> dict[int, str]:
    """{candidate_id: name} for the candidate nearest each SkyBoT known object (within radius)."""
    out = {}
    rows = conn.execute("SELECT ko.* FROM known_objects ko JOIN jobs j ON j.id = ko.job_id WHERE j.campaign_id = ?",
                        (campaign_id,)).fetchall()
    for k in rows:
        where, params = sky.box_sql(k["ra"], k["dec"], radius_arcsec / 3600.0 * 2)
        cands = conn.execute(f"SELECT id, ra, dec FROM candidates WHERE job_id = ? AND {where}", [k["job_id"], *params]).fetchall()
        if not cands:
            continue
        sep = SkyCoord(k["ra"], k["dec"], unit="deg").separation(SkyCoord([c["ra"] for c in cands], [c["dec"] for c in cands], unit="deg")).arcsec
        i = int(np.argmin(sep))
        if sep[i] <= radius_arcsec:
            out[cands[i]["id"]] = k["name"]
    return out
