"""Cross-night linking of nightly tracklets into arcs (amendment A6.4).

Two nightly tracklets a (time t_a) and b (t_b), dt = t_b - t_a, are compared at the midpoint
time: a is moved forward by v_a*dt/2, b backward by v_b*dt/2 (along great circles). Under constant
acceleration both predictions equal p_a + v_a*dt/2 exactly - the acceleration terms cancel - so
the tolerance needs only the fitted velocity errors: n_sigma*sqrt(s_a^2 + s_b^2)*dt/2 + floor.
The velocity change is checked separately (n_sigma*sigma + max_accel*dt), in components along /
across the connecting great circle so the comparison does not depend on the RA/Dec basis
rotating between the two positions.
"""
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u


def _move(ra, dec, vra, vdec, hours):
    """Position after `hours` along the great circle with on-sky rate (vra = dRA*cos(Dec), vdec)
    in arcsec/h (negative hours = backwards)."""
    speed = np.hypot(vra, vdec) * hours
    pa = np.arctan2(vra, vdec) + (np.pi if speed < 0 else 0.0)
    return SkyCoord(ra, dec, unit="deg").directional_offset_by(pa * u.rad, abs(speed) * u.arcsec)


def _components(at: SkyCoord, toward: SkyCoord, vra: float, vdec: float) -> np.ndarray:
    """Velocity (arcsec/h) as (along, across) the great circle from `at` toward `toward`."""
    pa = at.position_angle(toward).rad
    along = np.array([np.sin(pa), np.cos(pa)])          # unit vector in (east, north)
    across = np.array([np.cos(pa), -np.sin(pa)])
    v = np.array([vra, vdec])
    return np.array([v @ along, v @ across])


def link_pair(a: dict, b: dict, cfg: dict) -> dict | None:
    """Mismatch of tracklets a, b (dicts: epoch_mid_mjd, ra, dec, vra, vdec, sigma_v) or None if
    they cannot be the same object under cfg (max_gap_days, n_sigma, floor_arcsec,
    max_accel_arcsec_h_per_day)."""
    dt_h = (b["epoch_mid_mjd"] - a["epoch_mid_mjd"]) * 24.0
    if not (0 < dt_h <= cfg["max_gap_days"] * 24.0):
        return None
    pa_mid = _move(a["ra"], a["dec"], a["vra"], a["vdec"], dt_h / 2)
    pb_mid = _move(b["ra"], b["dec"], b["vra"], b["vdec"], -dt_h / 2)
    mismatch = float(pa_mid.separation(pb_mid).arcsec)
    sigma = float(np.hypot(a["sigma_v"], b["sigma_v"]))
    tol = cfg["n_sigma"] * sigma * dt_h / 2 + cfg["floor_arcsec"]
    if mismatch > tol:
        return None
    pa_, pb_ = SkyCoord(a["ra"], a["dec"], unit="deg"), SkyCoord(b["ra"], b["dec"], unit="deg")
    va = _components(pa_, pb_, a["vra"], a["vdec"])
    # at b the forward direction is PA(b->a) + 180 deg; its along AND across unit vectors are both
    # the negatives of those at PA(b->a)
    vb = -_components(pb_, pa_, b["vra"], b["vdec"])
    dv = float(np.hypot(*(vb - va)))
    dv_tol = cfg["n_sigma"] * sigma + cfg["max_accel_arcsec_h_per_day"] * dt_h / 24.0
    if dv > dv_tol:
        return None
    return {"mismatch_arcsec": mismatch, "tolerance_arcsec": tol, "dv_arcsec_h": dv, "dv_tolerance": dv_tol,
            "score": mismatch / tol + dv / dv_tol}


def build_arcs(tracklets: list[dict], cfg: dict) -> list[list[int]]:
    """Chains of tracklet indices (time-ordered), >= 2 nights each. Each tracklet links at most
    once forward and once backward - shortest gaps first, then best score; nights must differ."""
    order = sorted(range(len(tracklets)), key=lambda i: tracklets[i]["epoch_mid_mjd"])
    t = np.array([tr["epoch_mid_mjd"] for tr in tracklets])
    ra, dec = np.array([tr["ra"] for tr in tracklets]), np.array([tr["dec"] for tr in tracklets])
    vra, vdec = np.array([tr["vra"] for tr in tracklets]), np.array([tr["vdec"] for tr in tracklets])
    sig = np.array([tr["sigma_v"] for tr in tracklets])
    pairs = []
    for x, i in enumerate(order):
        later = np.array(order[x + 1:], dtype=int)
        if later.size == 0:
            continue
        # cheap flat-sky pre-screen (only discards pairs >> tolerance; survivors get the exact test)
        dt_h = (t[later] - t[i]) * 24.0
        cosd = np.cos(np.radians(dec[i]))
        ma_x = (ra[i] - ra[later]) * 3600 * cosd + (vra[i] + vra[later]) * dt_h / 2
        ma_y = (dec[i] - dec[later]) * 3600 + (vdec[i] + vdec[later]) * dt_h / 2
        tol = cfg["n_sigma"] * np.hypot(sig[i], sig[later]) * np.abs(dt_h) / 2 + cfg["floor_arcsec"]
        near = (np.hypot(ma_x, ma_y) < 2 * tol + 0.02 * np.hypot(vra[i], vdec[i]) * np.abs(dt_h) + 60) & (dt_h > 0) \
            & (dt_h <= cfg["max_gap_days"] * 24)
        for j in later[near]:
            j = int(j)
            if tracklets[j]["night"] == tracklets[i]["night"]:
                continue
            r = link_pair(tracklets[i], tracklets[j], cfg)
            if r is not None:
                # shortest gap first (least extrapolation), then best score: otherwise a skip link
                # (night 10 -> 13) can take the slots that 10 -> 12 -> 13 needs (real Phaethon case)
                gap = round(tracklets[j]["epoch_mid_mjd"] - tracklets[i]["epoch_mid_mjd"])
                pairs.append((gap, r["score"], i, j))
    pairs.sort()
    nxt, prv = {}, {}
    for _, _, i, j in pairs:
        if i in nxt or j in prv:
            continue
        nxt[i], prv[j] = j, i
    arcs = []
    for start in order:
        if start in prv or start not in nxt:
            continue
        chain = [start]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]])
        arcs.append(chain)
    return arcs
