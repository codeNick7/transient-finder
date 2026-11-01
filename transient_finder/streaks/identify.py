"""S5: identify a detected streak with a catalogued satellite, using HISTORICAL element sets valid
at the exposure (timeline rule T3: element-set epoch within max_tle_age_days of the frame).

Error model (S1 research): SGP4 + TLE positions are ~1-3 km off at the element-set epoch and the
error grows ~1 km/day (Levit & Marshall 2011, Adv. Space Res. 47:1107 - their method is 10x
better than SGP4's ~1 km/day), almost entirely ALONG-track. Along-track error only slides the
satellite along its own path (a timing offset), so the match is tight on direction and
cross-track offset and tolerant along the track: the predicted path over the exposure, extended by
along_track_slack_s on both sides, must lie on the streak's line.
"""
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time
import astropy.units as u
from skyfield.api import EarthSatellite, load, wgs84

PALOMAR = {"lat": 33.3563, "lon": -116.8650, "elevation_m": 1712.0}  # ZTF / P48 (MPC code I41)


def parse_3le(text: str) -> list[tuple[str, str, str]]:
    lines = [l.rstrip() for l in text.splitlines() if l.strip()]
    out = []
    for i in range(0, len(lines) - 2, 3):
        if lines[i].startswith("0 ") and lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            out.append((lines[i][2:].strip(), lines[i + 1], lines[i + 2]))
    return out


def valid_sets(records: list[tuple[str, str, str]], epoch_mjd: float, max_age_days: float, ts=None) -> list[EarthSatellite]:
    """Per NORAD id, the element set closest in time to epoch_mjd, if within max_age_days."""
    ts = ts or load.timescale()
    best = {}
    for name, l1, l2 in records:
        sat = EarthSatellite(l1, l2, name, ts)
        age = abs(sat.epoch.tt - Time(epoch_mjd, format="mjd", scale="utc").tt.jd)
        if age <= max_age_days and (sat.model.satnum not in best or age < best[sat.model.satnum][0]):
            best[sat.model.satnum] = (age, sat)
    return [s for _, s in best.values()]


def _predict(sats, times_mjd, ts, observer):
    t = ts.from_astropy(Time(times_mjd, format="mjd", scale="utc"))
    out = []
    for s in sats:
        topo = (s - observer).at(t)
        ra, dec, _ = topo.radec()
        alt, _, _ = topo.altaz()
        out.append((ra._degrees, dec.degrees, alt.degrees))
    return out


def identify(streak: dict, sats: list[EarthSatellite], cfg: dict, ts=None) -> dict:
    """streak: ra0, dec0, ra1, dec1, shutter_open_mjd, shutter_close_mjd. Returns the best match
    (or 'unidentified'), with cross-track offset (arcmin) and direction difference (deg)."""
    if not sats:
        return {"ident_status": "not_applicable", "ident_detail": "no element set within max_tle_age_days"}
    ts = ts or load.timescale()
    observer = wgs84.latlon(PALOMAR["lat"], PALOMAR["lon"], elevation_m=PALOMAR["elevation_m"])
    e0, e1 = SkyCoord(streak["ra0"], streak["dec0"], unit="deg"), SkyCoord(streak["ra1"], streak["dec1"], unit="deg")
    centre = e0.directional_offset_by(e0.position_angle(e1), e0.separation(e1) / 2)
    slack = cfg["along_track_slack_s"] / 86400.0
    t0, t1 = streak["shutter_open_mjd"] - slack, streak["shutter_close_mjd"] + slack
    coarse = _predict(sats, np.array([t0, (t0 + t1) / 2, t1]), ts, observer)
    # pre-screen: above the horizon and the predicted path passes within the streak's reach
    reach = e0.separation(e1).deg / 2 + cfg["max_cross_track_arcmin"] / 60.0 + 1.0
    cands = []
    for s, (ra, dec, alt) in zip(sats, coarse):
        if np.max(alt) <= 0:
            continue
        path = SkyCoord(ra, dec, unit="deg")
        # distance of the frame centre to the segment approximated by the three samples
        if np.min(centre.separation(path).deg) <= reach + float(path[0].separation(path[-1]).deg) / 2:
            cands.append(s)
    best = None
    n_line = max(int((t1 - t0) * 86400 / cfg["sample_s"]), 3)
    times = np.linspace(t0, t1, n_line)
    pa_streak = e0.position_angle(e1).deg % 180.0
    for s, (ra, dec, alt) in zip(cands, _predict(cands, times, ts, observer)):
        path = SkyCoord(ra, dec, unit="deg")
        # cross-track offset: minimum distance from the streak's line (great circle through its ends)
        # to the predicted path, measured only where the path is near the streak
        n = e0.cartesian.cross(e1.cartesian)
        n = n / n.norm()
        cross = np.degrees(np.arcsin(np.abs(path.cartesian.dot(n).value))) * 60.0
        near = centre.separation(path).deg <= reach
        if not near.any():
            continue
        k = int(np.argmin(np.where(near, cross, np.inf)))
        j = min(k + 1, len(path) - 1) if k + 1 < len(path) else k - 1
        pa_sat = path[min(k, j)].position_angle(path[max(k, j)]).deg % 180.0
        dang = abs(pa_sat - pa_streak) % 180.0
        dang = min(dang, 180.0 - dang)
        m = {"norad": int(s.model.satnum), "name": s.name, "cross_arcmin": float(cross[k]), "angle_diff_deg": float(dang),
             "alt_deg": float(alt[k]), "element_age_days": float(abs(s.epoch.tt - Time(times[k], format="mjd").tt.jd)),
             "t_mjd": float(times[k])}
        if best is None or (m["cross_arcmin"] / cfg["max_cross_track_arcmin"] + m["angle_diff_deg"] / cfg["max_angle_diff_deg"]
                            < best["cross_arcmin"] / cfg["max_cross_track_arcmin"] + best["angle_diff_deg"] / cfg["max_angle_diff_deg"]):
            best = m
    if best and best["cross_arcmin"] <= cfg["max_cross_track_arcmin"] and best["angle_diff_deg"] <= cfg["max_angle_diff_deg"]:
        sat = next(s for s in cands if int(s.model.satnum) == best["norad"])
        (ra_p, dec_p, _), = _predict([sat], np.array([streak["shutter_open_mjd"], streak["shutter_close_mjd"]]), ts, observer)
        # the predicted path ACROSS THE FRAME, densely sampled (a LEO satellite crosses a ZTF quadrant in ~1 s): the
        # open/close positions lie tens of degrees away, where the frame's TPV distortion polynomial is meaningless
        fine = np.arange(t0, t1, 0.02 / 86400.0)     # whole exposure + slack: the crossing can lie anywhere in it
        (ra_f, dec_f, _), = _predict([sat], fine, ts, observer)
        keep = centre.separation(SkyCoord(ra_f, dec_f, unit="deg")).deg <= reach
        return {"ident_status": "identified", "identified_norad": best["norad"], "identified_name": best["name"],
                "pred_track": [[float(a), float(d)] for a, d in zip(ra_f[keep], dec_f[keep])],
                "pred_ra0": float(ra_p[0]), "pred_dec0": float(dec_p[0]), "pred_ra1": float(ra_p[1]), "pred_dec1": float(dec_p[1]),
                "ident_offset_arcmin": best["cross_arcmin"], "ident_angle_diff_deg": best["angle_diff_deg"],
                "ident_detail": f"{len(sats)} valid sets, {len(cands)} near; alt {best['alt_deg']:.1f} deg, element age {best['element_age_days']:.2f} d"}
    detail = f"{len(sats)} valid sets, {len(cands)} near"
    if best:
        detail += f"; closest {best['name']} ({best['norad']}): {best['cross_arcmin']:.1f}' cross-track, {best['angle_diff_deg']:.1f} deg"
    return {"ident_status": "unidentified", "ident_detail": detail}
