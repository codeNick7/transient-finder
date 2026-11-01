#!/usr/bin/env python
"""Pick the 40 published objects to re-validate (plan revalidation_2026-11-01, R1) and record the
selection, its rule and every source URL in docs/validation/revalidation/.

NEOs (20): NEOs observed since --start (JPL SBDB last_obs, H <= --neo-h-max; optionally first
observed since --neo-first-obs) that ZTF itself reported to the MPC (obscode I41) inside the
public-ZTF window [--start, --end). Ranked by the number of I41 nights (capped at --max-nights:
more nights than we process earn nothing), then the most recent discovery (SBDB first_obs),
then PHA first, then brighter median I41 magnitude. (Measured 2026-11-01: only 13 NEOs first
observed in 2026 have I41 astrometry in the window, so the default does not require it.) Each one gets a ground-truth file of its I41
observations on the chosen nights (the format of the Phaethon/YR4 truth files).

SNe (20): ZTF Bright Transient Survey objects whose TNS name is 'SN...' (spectroscopically
classified on TNS), peak magnitude <= --sn-peak-mag-max, peak inside [--start, --sn-peak-end).
Ranked by peak magnitude (brightest first); type/redshift/discovery read from the TNS page.

    .venv/bin/python scripts/select_revalidation_targets.py
"""
import argparse
import datetime as dt
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astropy.time import Time

from transient_finder import config as config_module
from transient_finder.config import REPO_ROOT
from transient_finder.ingestion import mpc_client, published_catalogs as pc

OUT = REPO_ROOT / "docs" / "validation" / "revalidation"
CACHE = Path(config_module.load_config()["storage"]["raw_data_root"]) / "published_cache"


def cached_mpc_observations(designation: str) -> list[dict]:
    """MPC OBS80 lines cached on the raw volume (a 1,349-object scan takes ~40 min; a re-run
    must not repeat it). Delete the cache directory to re-query."""
    path = CACHE / "mpc_obs80" / (designation.replace(" ", "_").replace("/", "_") + ".txt")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = mpc_client.get_obs80_lines(designation)
        time.sleep(0.5)
        path.write_text("\n".join(lines))
    return [o for o in map(mpc_client.parse_obs80, path.read_text().splitlines()) if o is not None]


def cached_tns_object(iau_name: str) -> tuple[str, dict]:
    path = CACHE / "tns" / f"{iau_name}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url, d = pc.tns_object(iau_name)
        path.write_text(json.dumps({"url": url, "fields": d}))
    d = json.loads(path.read_text())
    return d["url"], d["fields"]


def pick_nights(obs: list[dict], max_nights: int) -> list[str]:
    """The nights with the most I41 observations (ties: earliest), returned in date order."""
    per = {}
    for o in obs:
        per.setdefault(o["utc"][:10], []).append(o)
    best = sorted(per, key=lambda n: (-len(per[n]), n))[:max_nights]
    return sorted(best)


def neo_rank_key(t: dict, max_nights: int):
    recency = -int(t["sbdb"]["first_obs"].replace("-", "")) if t["sbdb"].get("first_obs") else 0
    return (-min(t["n_i41_nights"], max_nights), recency, t["pha"] != "Y",
            t["median_i41_mag"] if t["median_i41_mag"] is not None else 99.0)


def select_neos(args) -> dict:
    url, pool = pc.sbdb_neos(args.neo_first_obs, args.start, args.neo_h_max)
    print(f"[neo] SBDB pool: {len(pool)} NEOs")
    # Newest discoveries first. The rank is (I41 nights capped, recency, ...): once n_neo objects
    # with the full night count are found, an OLDER discovery can no longer enter the top n_neo,
    # so the scan stops there - the same top n_neo as a full scan (MPC responses for old,
    # well-observed NEOs are up to ~2 MB / 9 s each: a full scan of ~1,350 takes ~2 h).
    pool.sort(key=lambda n: n.get("first_obs") or "", reverse=True)
    found, full, stopped_at = [], [], None
    for i, n in enumerate(pool):
        if len(full) >= args.n_neo and (n.get("first_obs") or "") < full[args.n_neo - 1]:
            stopped_at = {"index": i, "first_obs": n.get("first_obs"),
                          "reason": f"{args.n_neo} objects with {args.max_nights} I41 nights already found, all discovered later"}
            print(f"[neo] stopping at {i}/{len(pool)} (first_obs {n.get('first_obs')}): ranking cannot change")
            break
        if i and i % 50 == 0:
            print(f"[neo] {i}/{len(pool)} checked, {len(found)} with I41 astrometry in the window, {len(full)} with "
                  f"{args.max_nights}+ nights", flush=True)
        obs = [o for o in cached_mpc_observations(n["pdes"]) if o["obscode"] == "I41" and args.start <= o["utc"][:10] < args.end]
        if not obs:
            continue
        mags = [o["mag"] for o in obs if o["mag"] is not None]
        found.append({"designation": n["pdes"], "sbdb": n, "pha": n["pha"], "obs": obs,
                      "n_i41_obs": len(obs), "n_i41_nights": len({o["utc"][:10] for o in obs}),
                      "median_i41_mag": round(statistics.median(mags), 2) if mags else None})
        if found[-1]["n_i41_nights"] >= args.max_nights:
            full.append(n.get("first_obs") or "")
    found.sort(key=lambda t: neo_rank_key(t, args.max_nights))
    chosen = found[:args.n_neo]
    (OUT / "truth").mkdir(parents=True, exist_ok=True)
    for rank, t in enumerate(chosen, 1):
        nights = pick_nights(t["obs"], args.max_nights)
        obs = [o for o in t["obs"] if o["utc"][:10] in nights]
        t.update(rank=rank, nights=nights)
        truth = {"object": t["designation"], "source": f"{mpc_client.MPC_GET_OBS_URL} OBS80, obscode I41 only",
                 "retrieved_utc": dt.datetime.utcnow().isoformat(timespec="seconds"), "nights": nights,
                 "n_observations": len(obs), "observations": [{k: o[k] for k in ("utc", "mjd", "ra_deg", "dec_deg", "mag", "band", "obscode", "obs80")} for o in obs]}
        t["truth_file"] = str((OUT / "truth" / f"neo_{t['designation'].replace(' ', '_')}.json").relative_to(REPO_ROOT))
        (REPO_ROOT / t["truth_file"]).write_text(json.dumps(truth, indent=1))
        del t["obs"]
    return {"rule": "SBDB NEOs (last_obs >= %s, first_obs >= %s, H <= %s) with MPC I41 astrometry in [%s, %s); rank: I41 "
                    "nights (capped at %d) desc, most recent first_obs, PHA first, brighter median I41 mag"
                    % (args.start, args.neo_first_obs, args.neo_h_max, args.start, args.end, args.max_nights),
            "sbdb_query_url": url, "pool_size": len(pool), "scan_stopped_early": stopped_at,
            "with_i41_in_window_scanned": len(found), "selected": chosen,
            "not_selected": [{"designation": t["designation"], "n_i41_nights": t["n_i41_nights"], "median_i41_mag": t["median_i41_mag"]}
                             for t in found[args.n_neo:]]}


def frame_contains(f: dict, ra: float, dec: float, margin_px: float = 30.0) -> bool:
    """Is (ra, dec) on this quadrant image? (TAN WCS from the IRSA search metadata; 3072 x 3080 px.)"""
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crpix = [float(f["crpix1"]), float(f["crpix2"])]
    w.wcs.crval = [float(f["crval1"]), float(f["crval2"])]
    w.wcs.cd = [[float(f["cd11"]), float(f["cd12"])], [float(f["cd21"]), float(f["cd22"])]]
    x, y = w.wcs_world2pix(ra, dec, 1)
    return bool(margin_px < x < 3072 - margin_px and margin_px < y < 3080 - margin_px)


def jpl_frames_for_night(designation: str, night: str, q: dict) -> list[dict]:
    """ZTF frames of one night whose footprint contains the object's JPL position at that frame's
    mid-exposure (hourly Horizons ephemeris, linearly interpolated), passing ZTF's quality flags."""
    from astropy.time import Time as T
    from transient_finder.ingestion import horizons_client, irsa_client
    from transient_finder.timeline import metadata_epoch
    eph = horizons_client.ephemeris_range(designation, f"{night} 02:00", f"{night} 14:00", "1 h")
    mjd = np.array([T(dt.datetime.strptime(e["utc"], "%Y-%b-%d %H:%M")).mjd for e in eph])
    ra = np.unwrap(np.radians([e["ra_deg"] for e in eph]))
    dec = np.array([e["dec_deg"] for e in eph])
    mid = len(eph) // 2
    frames = irsa_client.search_science_frames(eph[mid]["ra_deg"], eph[mid]["dec_deg"], night, (T(night) + 1).iso[:10])
    out = []
    for f in frames:
        t = metadata_epoch(f["obsjd"], f["exptime"]).mjd
        if not (mjd[0] <= t <= mjd[-1]):
            continue
        r, d = float(np.degrees(np.interp(t, mjd, ra)) % 360), float(np.interp(t, mjd, dec))
        if frame_contains(f, r, d) and seed_good_frame(f, q):
            out.append({"obsjd": f["obsjd"], "filtercode": f["filtercode"], "field": f["field"], "maglimit": f.get("maglimit"),
                        "ra": round(r, 6), "dec": round(d, 6), "mid_mjd": t})
    # the object usually stays on one field during a night but IRSA was asked at ONE point: ask
    # again at the first/last hour's position to catch frames the object moved onto
    for k in (0, len(eph) - 1):
        for f in irsa_client.search_science_frames(eph[k]["ra_deg"], eph[k]["dec_deg"], night, (T(night) + 1).iso[:10]):
            t = metadata_epoch(f["obsjd"], f["exptime"]).mjd
            if any(abs(t - o["mid_mjd"]) < 1e-6 for o in out) or not (mjd[0] <= t <= mjd[-1]):
                continue
            r, d = float(np.degrees(np.interp(t, mjd, ra)) % 360), float(np.interp(t, mjd, dec))
            if frame_contains(f, r, d) and seed_good_frame(f, q):
                out.append({"obsjd": f["obsjd"], "filtercode": f["filtercode"], "field": f["field"], "maglimit": f.get("maglimit"),
                            "ra": round(r, 6), "dec": round(d, 6), "mid_mjd": t})
    return sorted(out, key=lambda o: o["mid_mjd"])


def select_neos_jpl(args) -> dict:
    """User decision 2026-11-01: only 15 NEOs have ZTF (I41) astrometry in the window, so 5 more
    are recent NEOs ZTF did NOT report, placed on ZTF frames by their JPL orbit (Horizons). Pool:
    the same SBDB query, first observed since --jpl-first-obs, with no I41 observation in the
    window. Bright nights: V <= --jpl-vmax, Dec >= -28 (ZTF sky), solar elongation >= 90 deg.
    Rank: nights with >= 2 frames containing the object (capped at --max-nights) desc, then
    brightest V. Nights are checked brightest first; at most --jpl-max-checked candidates."""
    from transient_finder.ingestion import horizons_client
    q = config_module.load_config().get("quality", {})
    url, pool = pc.sbdb_neos(args.neo_first_obs, args.start, args.neo_h_max)
    reported = {n["pdes"] for n in pool if any(o["obscode"] == "I41" and args.start <= o["utc"][:10] < args.end
                                                  for o in cached_mpc_observations(n["pdes"]))}
    cands = [n for n in pool if n["pdes"] not in reported and (n.get("first_obs") or "") >= args.jpl_first_obs]
    print(f"[neo-jpl] {len(cands)} recent NEOs without ZTF astrometry in the window ({len(reported)} with)", flush=True)
    bright = []
    for n in cands:
        try:
            eph = horizons_client.ephemeris_range(n["pdes"], f"{args.start} 08:00", f"{args.end} 08:00", "1 d")
        except Exception as exc:
            print(f"[neo-jpl] {n['pdes']}: {exc}", flush=True)
            continue
        nights = [e for e in eph if e["vmag"] is not None and e["vmag"] <= args.jpl_vmax and e["dec_deg"] >= -28
                  and (e["elong_deg"] or 0) >= 90 and dt.datetime.strptime(e["utc"], "%Y-%b-%d %H:%M").date().isoformat() < args.end]
        if nights:
            bright.append({"designation": n["pdes"], "sbdb": n, "pha": n["pha"], "min_v": min(e["vmag"] for e in nights),
                           "bright_nights": sorted(nights, key=lambda e: e["vmag"])})
    bright.sort(key=lambda t: t["min_v"])
    print(f"[neo-jpl] {len(bright)} reach V <= {args.jpl_vmax} on ZTF-observable nights", flush=True)
    found = []
    for t in bright[:args.jpl_max_checked]:
        nights = []
        for e in t["bright_nights"]:
            night = dt.datetime.strptime(e["utc"], "%Y-%b-%d %H:%M").date().isoformat()
            fr = None
            for attempt in range(3):           # IRSA answers 504 under load (seen 2026-11-01); wait and retry
                try:
                    fr = jpl_frames_for_night(t["designation"], night, q)
                    break
                except Exception as exc:
                    print(f"[neo-jpl] {t['designation']} {night}: {exc} (attempt {attempt + 1})", flush=True)
                    time.sleep(60)
            if fr is None:
                t.setdefault("nights_not_checked", []).append(night)    # recorded, never silently treated as 'no frames'
                continue
            if len(fr) >= 2:
                nights.append({"night": night, "vmag": e["vmag"], "frames": fr})
            if len(nights) >= args.max_nights:
                break
        t.update(n_nights=len(nights), nights=sorted(nights, key=lambda x: x["night"]))
        print(f"[neo-jpl] {t['designation']}: V {t['min_v']:.2f}, {len(nights)} night(s) with >= 2 frames", flush=True)
        if nights:
            found.append(t)
    found.sort(key=lambda t: (-min(t["n_nights"], args.max_nights), t["min_v"]))
    chosen = found[:args.n_neo_jpl]
    for rank, t in enumerate(chosen, 1):
        t["rank"] = rank
        del t["bright_nights"]
    return {"rule": ("recent NEOs (SBDB first_obs >= %s, H <= %s, last_obs >= %s) with NO MPC I41 observation in [%s, %s); "
             "on ZTF frames per JPL Horizons on nights with V <= %s, Dec >= -28, elongation >= 90; rank: nights with >= 2 frames "
             "(capped %d) desc, brightest V" % (args.jpl_first_obs, args.neo_h_max, args.start, args.start, args.end, args.jpl_vmax,
                                                 args.max_nights)),
            "sbdb_query_url": url, "pool_without_i41": len(cands), "bright_enough": len(bright),
            "checked": [t["designation"] for t in bright[:args.jpl_max_checked]], "selected": chosen}


def seed_good_frame(f: dict, q: dict) -> bool:
    from transient_finder.quality import quality_problems
    if f.get("infobits") in (None, ""):
        return True
    return not quality_problems(int(f["infobits"]), float(f.get("seeing") or 0.0), float(f["maglimit"]) if f.get("maglimit") else None,
                                q.get("max_seeing_arcsec"), q.get("min_maglim"), bool(q.get("allow_bit25_for_astrometry", False)),
                                bool(q.get("allow_bit26_for_astrometry", False)))


def select_sne(args) -> dict:
    url, rows = pc.bts_transients(args.start, args.sn_peak_end)
    pool = [x for x in rows if x["IAUID"].startswith("SN") and x["peakmag"] <= args.sn_peak_mag_max
            and args.start <= Time(x["peak_jd"], format="jd").iso[:10] < args.sn_peak_end]
    pool.sort(key=lambda x: x["peakmag"])
    print(f"[sn] BTS: {len(rows)} transients, {len(pool)} TNS-classified SNe with peak <= {args.sn_peak_mag_max}")
    chosen = []
    for rank, x in enumerate(pool[:args.n_sn], 1):
        tns_url, tns = cached_tns_object(x["IAUID"])
        chosen.append({"rank": rank, "ztf_id": x["ZTFID"], "iau_name": x["IAUID"], "ra_deg": x["ra_deg"], "dec_deg": x["dec_deg"],
                       "bts_peak_utc": Time(x["peak_jd"], format="jd").isot[:19], "bts_peak_mag": x["peakmag"],
                       "bts_peak_filter": x["peakfilt"], "bts_type": x["type"], "bts_redshift": x["redshift"],
                       "tns_url": tns_url, "tns": tns})
        print(f"[sn] {rank:2d} {x['IAUID']:12s} peak {x['peakmag']:.2f}  TNS type {tns.get('type')!r} z={tns.get('redshift')!r}")
    return {"rule": "BTS objects with a TNS 'SN' name, peak mag <= %s, peak in [%s, %s); rank: peak mag (brightest first)"
                    % (args.sn_peak_mag_max, args.start, args.sn_peak_end),
            "bts_query_url": url, "bts_rows": len(rows), "pool_size": len(pool), "selected": chosen}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default="2026-06-01")
    p.add_argument("--end", default="2026-09-01", help="end of public ZTF data (measured 2026-11-01)")
    p.add_argument("--sn-peak-end", default="2026-08-20", help="peak early enough that frames after it exist")
    p.add_argument("--neo-first-obs", default="1800-01-01")
    p.add_argument("--neo-h-max", type=float, default=22.0)
    p.add_argument("--sn-peak-mag-max", type=float, default=18.5)
    p.add_argument("--n-neo", type=int, default=20)
    p.add_argument("--n-sn", type=int, default=20)
    p.add_argument("--max-nights", type=int, default=3)
    p.add_argument("--only", choices=("neo", "sn", "neo-jpl"))
    p.add_argument("--n-neo-jpl", type=int, default=5)
    p.add_argument("--jpl-first-obs", default="2026-01-01")
    p.add_argument("--jpl-vmax", type=float, default=19.5)
    p.add_argument("--jpl-max-checked", type=int, default=25)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = {"retrieved_utc": dt.datetime.utcnow().isoformat(timespec="seconds"), "args": vars(args)}
    if args.only in (None, "neo"):
        (OUT / "neo_selection.json").write_text(json.dumps(stamp | select_neos(args), indent=1))
    if args.only in (None, "neo-jpl"):
        (OUT / "neo_jpl_selection.json").write_text(json.dumps(stamp | select_neos_jpl(args), indent=1, default=str))
    if args.only in (None, "sn"):
        (OUT / "sn_selection.json").write_text(json.dumps(stamp | select_sne(args), indent=1))


if __name__ == "__main__":
    main()
