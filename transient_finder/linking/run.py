"""Linking pipeline (amendment A6): per campaign night, the H1-passed candidates -> stationary
flags -> within-night tracklets; then cross-night arcs over all nightly tracklets; digest2 on
both. Idempotent (A6.6, review B5/B6): a linking_runs row per (campaign, night, kind) with the
config hash; the same hash is a no-op, a changed config replaces exactly that night's rows.
Commit per night."""
import hashlib
import json
import sqlite3
import time

import numpy as np
from astropy.coordinates import SkyCoord

from transient_finder import db
from transient_finder.linking import cross_night, intra_night

INTRA_LINKER = "intra_kdtree_v1"
ARC_LINKER = "arc_midpoint_v1"
ARC_NIGHT = "all"


def config_hash(cfg: dict, extra=None) -> str:
    return hashlib.sha1(json.dumps({"cfg": cfg, "extra": extra}, sort_keys=True, default=str).encode()).hexdigest()[:16]


class InputsNotReady(Exception):
    """The night has candidates the H1 filters have not evaluated yet."""


def night_inputs(conn: sqlite3.Connection, campaign_id: int, night: str, cfg: dict) -> tuple[list, list[sqlite3.Row]]:
    jobs = conn.execute("SELECT * FROM jobs WHERE campaign_id = ? AND night = ? AND status = 'detected' "
                        "ORDER BY epoch_mid_mjd", (campaign_id, night)).fetchall()
    unfiltered = conn.execute(f"SELECT COUNT(*) FROM candidates WHERE rejection_reason IS NULL AND job_id IN "
                              f"({','.join('?' * len(jobs))})", [j["id"] for j in jobs]).fetchone()[0] if jobs else 0
    if unfiltered:
        raise InputsNotReady(f"{unfiltered} candidate(s) of night {night} not filtered yet - run filter_candidates.py")
    sql = "SELECT id, ra, dec FROM candidates WHERE job_id = ? AND rejection_reason = ''"
    params_extra = []
    if cfg.get("braai_min") is not None:
        sql += " AND rb_score >= ?"
        params_extra = [cfg["braai_min"]]
    per_job = [(j, conn.execute(sql, [j["id"], *params_extra]).fetchall()) for j in jobs]
    return per_job, jobs


def _sky_motion(p0: np.ndarray, v: np.ndarray, centre: tuple[float, float]) -> tuple[float, float, float, float]:
    """(ra, dec) at the tracklet's mean time and on-sky rate (dRA*cos(Dec), dDec) in arcsec/h."""
    pts = np.array([p0 - v * 0.25, p0, p0 + v * 0.25])
    ra, dec = intra_night.from_tangent_plane(pts, *centre)
    before, after = SkyCoord(ra[0], dec[0], unit="deg"), SkyCoord(ra[2], dec[2], unit="deg")
    dlon, dlat = before.spherical_offsets_to(after)
    return float(ra[1]), float(dec[1]), float(dlon.arcsec / 0.5), float(dlat.arcsec / 0.5)


def _insert_tracklet(conn, campaign, night, kind, linker, chash, members: list[int], filters: set[str], *,
                     epoch_mid, ra_mid, dec_mid, ra_rate, dec_rate, sigma_rate, rms, tmin, tmax, n_frames) -> int:
    cur = conn.execute(
        """INSERT INTO tracklets (patch_id, filtercode, vra, vdec, ra_0, dec_0, ra_ref, dec_ref, tref, tmin, tmax,
               n, candidate_ids, campaign_id, night, kind, linker, config_hash, rms_arcsec, ra_rate_arcsec_h,
               dec_rate_arcsec_h, sigma_rate_arcsec_h, epoch_mid_mjd, ra_mid, dec_mid, n_frames, filters)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (campaign["name"], "+".join(sorted(filters)),
         None if ra_rate is None else ra_rate * 24 / 3600, None if dec_rate is None else dec_rate * 24 / 3600,
         ra_mid, dec_mid, ra_mid, dec_mid, epoch_mid, tmin, tmax, len(members), json.dumps(members), campaign["id"],
         night, kind, linker, chash, rms, ra_rate, dec_rate, sigma_rate, epoch_mid, ra_mid, dec_mid, n_frames,
         "+".join(sorted(filters))))
    db.add_tracklet_members(conn, cur.lastrowid, members)
    return cur.lastrowid


def set_confidence(conn: sqlite3.Connection, tracklet_id: int, cfg: dict) -> None:
    """Tracklet-level braai (A6.3, measured on Phaethon 2026-10-31): every real nightly tracklet of
    Phaethon/Philippina had >= 2 members with rb >= 0.5; none of the 26 unmatched tracklets had
    one. A tier for ranking and review - nothing is deleted on it (the faint 1999 XG134 is real
    and 'low')."""
    rb = [r[0] for r in conn.execute("SELECT c.rb_score FROM tracklet_members m JOIN candidates c ON c.id = m.candidate_id "
                                     "WHERE m.tracklet_id = ? AND c.rb_score IS NOT NULL", (tracklet_id,))]
    n_real = sum(x >= cfg["tracklet_braai_real"] for x in rb)
    conn.execute("UPDATE tracklets SET braai_max = ?, braai_n_real = ?, confidence = ? WHERE id = ?",
                 (max(rb) if rb else None, n_real, "high" if n_real >= cfg["high_confidence_min_real"] else "low", tracklet_id))


def _drop(conn, campaign_id: int, night: str, kind: str) -> None:
    ids = [r[0] for r in conn.execute("SELECT id FROM tracklets WHERE campaign_id = ? AND night = ? AND kind = ?",
                                      (campaign_id, night, kind))]
    db.delete_tracklets(conn, ids)


def link_night(conn: sqlite3.Connection, campaign: sqlite3.Row, night: str, cfg: dict, force: bool = False) -> dict:
    intra_cfg = {k: v for k, v in cfg.items() if k != "cross_night"}
    t0 = time.time()
    per_job, jobs = night_inputs(conn, campaign["id"], night, cfg)
    rows_all = [c for _, cs in per_job for c in cs]
    # the key covers the config AND the exact inputs: a reprocessed frame or changed H1 thresholds
    # change the inputs, so the night is re-linked even with an unchanged linking config
    chash = config_hash(intra_cfg, [INTRA_LINKER, sorted(c["id"] for c in rows_all)])
    done = conn.execute("SELECT config_hash FROM linking_runs WHERE campaign_id = ? AND night = ? AND kind = 'intra_night'",
                        (campaign["id"], night)).fetchone()
    if done and done[0] == chash and not force:
        return {"night": night, "skipped": "same config and inputs already linked"}
    if not rows_all:
        frames, flags = [], []
    else:
        centre = intra_night.plane_centre(np.array([c["ra"] for c in rows_all]), np.array([c["dec"] for c in rows_all]))
        frames = [intra_night.Frame(epoch_mjd=j["epoch_mid_mjd"],
                                    xy=intra_night.tangent_plane(np.array([c["ra"] for c in cs]), np.array([c["dec"] for c in cs]), *centre)
                                    if cs else np.empty((0, 2)),
                                    ids=np.array([c["id"] for c in cs]), label=j["filtercode"]) for j, cs in per_job]
        flags = intra_night.stationary_flags(frames, cfg["r_stationary_arcsec"], cfg["v_min_deg_day"])
    # stationary flag on the inputs (A6.2); only moving inputs go to the linker
    for f, fl in zip(frames, flags):
        conn.executemany("UPDATE candidates SET stationary = ? WHERE id = ?", [(int(s), int(i)) for i, s in zip(f.ids, fl)])
    moving = [intra_night.Frame(epoch_mjd=f.epoch_mjd, xy=f.xy[~fl], ids=f.ids[~fl], label=f.label)
              for f, fl in zip(frames, flags)]
    found = intra_night.find_tracklets(moving, intra_cfg) if moving else []
    _drop(conn, campaign["id"], ARC_NIGHT, "arc")       # arcs depend on the nightly tracklets
    _drop(conn, campaign["id"], night, "intra_night")
    new_ids = []
    for r in found:
        ra, dec, vra, vdec = _sky_motion(np.array(r["p0"]), np.array(r["v"]), centre)
        epochs = [moving[k].epoch_mjd for k in r["frame_index"]]
        new_ids.append(_insert_tracklet(conn, campaign, night, "intra_night", INTRA_LINKER, chash, r["candidate_ids"],
                                        set(r["labels"]), epoch_mid=r["epoch_mid_mjd"], ra_mid=ra, dec_mid=dec,
                                        ra_rate=vra, dec_rate=vdec, sigma_rate=r["sigma_v"], rms=r["rms"],
                                        tmin=min(epochs), tmax=max(epochs), n_frames=r["n"]))
        set_confidence(conn, new_ids[-1], cfg)
    n_inputs = sum(len(f.ids) for f in frames)
    conn.execute("INSERT OR REPLACE INTO linking_runs (campaign_id, night, kind, config_hash, n_tracklets, n_inputs, runtime_s) "
                 "VALUES (?, ?, 'intra_night', ?, ?, ?, ?)", (campaign["id"], night, chash, len(new_ids), n_inputs, time.time() - t0))
    conn.execute("DELETE FROM linking_runs WHERE campaign_id = ? AND kind = 'arc'", (campaign["id"],))
    conn.commit()
    return {"night": night, "frames": len(frames), "inputs": n_inputs,
            "stationary": int(sum(fl.sum() for fl in flags)), "tracklets": len(new_ids), "tracklet_ids": new_ids,
            "runtime_s": round(time.time() - t0, 2)}


def link_arcs(conn: sqlite3.Connection, campaign: sqlite3.Row, cfg: dict, force: bool = False) -> dict:
    nightly = conn.execute("SELECT * FROM tracklets WHERE campaign_id = ? AND kind = 'intra_night' ORDER BY epoch_mid_mjd",
                           (campaign["id"],)).fetchall()
    chash = config_hash(cfg["cross_night"], [ARC_LINKER, [t["id"] for t in nightly]])
    done = conn.execute("SELECT config_hash FROM linking_runs WHERE campaign_id = ? AND night = ? AND kind = 'arc'",
                        (campaign["id"], ARC_NIGHT)).fetchone()
    if done and done[0] == chash and not force:
        return {"skipped": "same config and tracklets already linked"}
    t0 = time.time()
    tracks = [{"id": t["id"], "night": t["night"], "epoch_mid_mjd": t["epoch_mid_mjd"], "ra": t["ra_mid"], "dec": t["dec_mid"],
               "vra": t["ra_rate_arcsec_h"], "vdec": t["dec_rate_arcsec_h"], "sigma_v": t["sigma_rate_arcsec_h"]} for t in nightly]
    arcs = cross_night.build_arcs(tracks, cfg["cross_night"])
    _drop(conn, campaign["id"], ARC_NIGHT, "arc")
    new_ids = []
    for chain in arcs:
        parts = [nightly[i] for i in chain]
        members = [m for p in parts for m in db.tracklet_candidate_ids(conn, p["id"])]
        filters = set("+".join(p["filters"] for p in parts).split("+"))
        aid = _insert_tracklet(conn, campaign, ARC_NIGHT, "arc", ARC_LINKER, chash, members, filters,
                               epoch_mid=float(np.mean([p["epoch_mid_mjd"] for p in parts])), ra_mid=None, dec_mid=None,
                               ra_rate=None, dec_rate=None, sigma_rate=None, rms=None,
                               tmin=min(p["tmin"] for p in parts), tmax=max(p["tmax"] for p in parts),
                               n_frames=sum(p["n_frames"] for p in parts))
        for pos, (i, p) in enumerate(zip(chain, parts)):
            mismatch = None
            if pos:
                r = cross_night.link_pair(tracks[chain[pos - 1]], tracks[i], cfg["cross_night"])
                mismatch = None if r is None else r["mismatch_arcsec"]
            conn.execute("INSERT INTO tracklet_links (arc_id, tracklet_id, position, mismatch_arcsec) VALUES (?, ?, ?, ?)",
                         (aid, p["id"], pos, mismatch))
        set_confidence(conn, aid, cfg)
        new_ids.append(aid)
    conn.execute("INSERT OR REPLACE INTO linking_runs (campaign_id, night, kind, config_hash, n_tracklets, n_inputs, runtime_s) "
                 "VALUES (?, ?, 'arc', ?, ?, ?, ?)", (campaign["id"], ARC_NIGHT, chash, len(new_ids), len(nightly), time.time() - t0))
    conn.commit()
    return {"nightly_tracklets": len(nightly), "arcs": len(new_ids), "arc_ids": new_ids, "runtime_s": round(time.time() - t0, 2)}
