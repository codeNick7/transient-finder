"""Within-night constant-velocity linking (amendment A6.1), in the style of MOPS findTracklets
(Kubica et al. 2007): seed pairs, predict into the night's other frames, accept straight-line
fits. Deterministic and pure: arrays in, tracklets out (no database, no I/O).

Units: positions in arcsec on one tangent plane per night, times in MJD, rates in arcsec/hour.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

ARCSEC_PER_HOUR_PER_DEG_PER_DAY = 3600.0 / 24.0  # 1 deg/day = 150 arcsec/h
SAME_EPOCH_S = 1.0


@dataclass
class Frame:
    epoch_mjd: float
    xy: np.ndarray            # (N, 2) arcsec on the night's tangent plane
    ids: np.ndarray           # (N,) candidate ids
    label: str = ""           # e.g. job id / filter, carried into the result
    tree: cKDTree = field(init=False, repr=False)

    def __post_init__(self):
        self.xy = np.asarray(self.xy, dtype=float).reshape(-1, 2)
        self.ids = np.asarray(self.ids)
        self.tree = cKDTree(self.xy) if len(self.xy) else None


def tangent_plane(ra_deg, dec_deg, ra0_deg: float, dec0_deg: float) -> np.ndarray:
    """Gnomonic projection (arcsec) about (ra0, dec0): great circles become straight lines, so
    a constant-velocity track stays straight; scale error < 1e-4 within 0.6 deg of the centre."""
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    ra0, dec0 = np.radians(ra0_deg), np.radians(dec0_deg)
    cosc = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    xi = np.cos(dec) * np.sin(ra - ra0) / cosc
    eta = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cosc
    return np.degrees(np.c_[xi, eta]) * 3600.0


def from_tangent_plane(xy_arcsec: np.ndarray, ra0_deg: float, dec0_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Inverse gnomonic projection: tangent-plane arcsec -> (ra, dec) degrees."""
    xy = np.atleast_2d(xy_arcsec)
    xi, eta = np.radians(xy[:, 0] / 3600.0), np.radians(xy[:, 1] / 3600.0)
    ra0, dec0 = np.radians(ra0_deg), np.radians(dec0_deg)
    rho = np.hypot(xi, eta)
    c = np.arctan(rho)
    with np.errstate(invalid="ignore", divide="ignore"):
        dec = np.where(rho == 0, dec0, np.arcsin(np.cos(c) * np.sin(dec0) + eta * np.sin(c) * np.cos(dec0) / rho))
        ra = ra0 + np.where(rho == 0, 0.0, np.arctan2(xi * np.sin(c), rho * np.cos(dec0) * np.cos(c) - eta * np.sin(dec0) * np.sin(c)))
    return np.degrees(ra) % 360.0, np.degrees(dec)


def plane_centre(ra_deg: np.ndarray, dec_deg: np.ndarray) -> tuple[float, float]:
    """Mean direction of a set of positions (RA wrap-safe)."""
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    v = np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)].mean(axis=0)
    return float(np.degrees(np.arctan2(v[1], v[0])) % 360.0), float(np.degrees(np.arcsin(v[2] / np.linalg.norm(v))))


def stationary_flags(frames: list[Frame], r_stat_arcsec: float, v_min_deg_day: float) -> list[np.ndarray]:
    """A detection is stationary if another frame of the night, at least r_stat / v_min later (or
    earlier), has a detection within r_stat: anything moving at >= v_min would have left r_stat by
    then. Detections of that same source in the frames in between are flagged too. Returns one
    boolean array per frame."""
    v_min = v_min_deg_day * ARCSEC_PER_HOUR_PER_DEG_PER_DAY
    min_dt_h = r_stat_arcsec / v_min if v_min > 0 else 0.0
    flags = [np.zeros(len(f.ids), dtype=bool) for f in frames]
    for i, fi in enumerate(frames):
        for j, fj in enumerate(frames):
            if j <= i or fi.tree is None or fj.tree is None:
                continue
            if abs(fj.epoch_mjd - fi.epoch_mjd) * 24.0 < min_dt_h:
                continue
            for a, bs in enumerate(fi.tree.query_ball_tree(fj.tree, r_stat_arcsec)):
                if bs:
                    flags[i][a] = True
                    flags[j][bs] = True
    # the same source in the frames in between: a detection within r_stat of a PROVEN stationary
    # detection in another frame of the night is that source
    proven = [f.copy() for f in flags]
    for i, fi in enumerate(frames):
        for j, fj in enumerate(frames):
            if i == j or fi.tree is None or fj.tree is None or not proven[j].any():
                continue
            src = cKDTree(fj.xy[proven[j]])
            d, _ = src.query(fi.xy, distance_upper_bound=r_stat_arcsec)
            flags[i] |= np.isfinite(d)
    return flags


def fit_line(t_h: np.ndarray, xy: np.ndarray) -> dict:
    """Least-squares constant-velocity fit about the mean time. Returns the position at the mean
    time, velocity (arcsec/h) and residual RMS (arcsec, 2-D)."""
    tc = t_h - t_h.mean()
    s = float(np.sum(tc ** 2))
    v = (tc[:, None] * (xy - xy.mean(axis=0))).sum(axis=0) / s
    p0 = xy.mean(axis=0)
    resid = xy - (p0 + tc[:, None] * v)
    return {"p0": p0, "v": v, "rms": float(np.sqrt(np.mean(np.sum(resid ** 2, axis=1)))), "sum_tc2": s}


def find_tracklets(frames: list[Frame], cfg: dict) -> list[dict]:
    """Tracklets of >= cfg['min_points'] detections in distinct frames. cfg keys: v_min_deg_day,
    v_max_deg_day, sigma_pos_arcsec, n_sigma, min_link_radius_arcsec, min_points, max_rms_arcsec."""
    frames = sorted([f for f in frames if f.tree is not None], key=lambda f: f.epoch_mjd)
    nf = len(frames)
    if nf < cfg["min_points"]:
        return []
    t = np.array([f.epoch_mjd for f in frames])
    v_min = cfg["v_min_deg_day"] * ARCSEC_PER_HOUR_PER_DEG_PER_DAY
    v_max = cfg["v_max_deg_day"] * ARCSEC_PER_HOUR_PER_DEG_PER_DAY
    epoch_groups = []
    for k in range(nf):
        if epoch_groups and (t[k] - t[epoch_groups[-1][0]]) * 86400.0 < SAME_EPOCH_S:
            epoch_groups[-1].append(k)
        else:
            epoch_groups.append([k])
    seeds = []
    for i in range(nf):
        for j in range(i + 1, nf):
            dt_h = (t[j] - t[i]) * 24.0
            if dt_h * 3600.0 < SAME_EPOCH_S:
                continue
            neighbours = frames[i].tree.query_ball_tree(frames[j].tree, v_max * dt_h)
            a = np.repeat(np.arange(len(neighbours)), [len(n) for n in neighbours])
            if a.size == 0:
                continue
            b = np.concatenate([np.asarray(n, dtype=int) for n in neighbours if n])
            sep = np.hypot(*(frames[j].xy[b] - frames[i].xy[a]).T)
            keep = sep >= v_min * dt_h
            a, b = a[keep], b[keep]
            if a.size == 0:
                continue
            members = np.full((a.size, nf), -1, dtype=np.int64)
            members[:, i], members[:, j] = a, b
            # frames sharing an epoch (e.g. two quadrants of one exposure) form one group: a
            # moving object has ONE position per epoch, so only the nearest hit in the group counts
            for group in epoch_groups:
                if any(min(abs(t[k] - t[i]), abs(t[k] - t[j])) * 86400.0 < SAME_EPOCH_S for k in group):
                    continue
                k0 = group[0]
                wa, wb = (t[j] - t[k0]) / (t[j] - t[i]), (t[k0] - t[i]) / (t[j] - t[i])
                pred = frames[i].xy[a] * wa + frames[j].xy[b] * wb
                radius = max(cfg["min_link_radius_arcsec"], cfg["n_sigma"] * cfg["sigma_pos_arcsec"] * np.hypot(wa, wb))
                best = np.full(a.size, np.inf)
                for k in group:
                    d, idx = frames[k].tree.query(pred, distance_upper_bound=radius)
                    better = d < best
                    best[better] = d[better]
                    members[better, k] = idx[better]
                    for other in group:
                        if other != k:
                            members[better, other] = -1
            enough = (members >= 0).sum(axis=1) >= cfg["min_points"]
            seeds.append(members[enough])
    if not seeds:
        return []
    unique = np.unique(np.vstack(seeds), axis=0)
    found = []
    for m in unique:
        used = np.where(m >= 0)[0]
        xy = np.array([frames[k].xy[m[k]] for k in used])
        t_h = (t[used] - t[used].mean()) * 24.0
        fit = fit_line(t_h, xy)
        speed = float(np.hypot(*fit["v"]))
        if fit["rms"] > cfg["max_rms_arcsec"] or not (v_min <= speed <= v_max):
            continue
        sigma = max(cfg["sigma_pos_arcsec"], fit["rms"])
        found.append({"frame_index": used.tolist(), "det_index": m[used].tolist(),
                      "candidate_ids": [int(frames[k].ids[m[k]]) for k in used],
                      "labels": [frames[k].label for k in used],
                      "epoch_mid_mjd": float(t[used].mean()), "p0": fit["p0"].tolist(), "v": fit["v"].tolist(),
                      "sigma_v": float(sigma / np.sqrt(fit["sum_tc2"])), "rms": fit["rms"], "n": int(used.size),
                      "speed_arcsec_h": speed})
    # greedy de-duplication: most points first, then best fit; each detection used once
    found.sort(key=lambda r: (-r["n"], r["rms"]))
    taken, out = set(), []
    for r in found:
        keys = {(k, d) for k, d in zip(r["frame_index"], r["det_index"])}
        if keys & taken:
            continue
        taken |= keys
        out.append(r)
    return out
