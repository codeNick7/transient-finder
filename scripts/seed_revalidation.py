#!/usr/bin/env python
"""Seed one campaign per re-validation target (plan revalidation_2026-11-01, R2.1), up to 3 nights
each, through scripts/seed_jobs.py (so its window, mid-exposure and quality-flag rules apply
unchanged; this script only decides cones and nights).

- NEO 'reval-neo-<desig>': the nights chosen at selection (the ones with ZTF/I41 astrometry);
  per night one 60" cone at the median I41 position, queried only within the night's I41 time
  span +-30 min (the object moves; frames hours away would not contain it at that point).
- SN 'reval-sn-<name>': one 60" cone at the TNS position; the up-to-3 nights nearest the BTS peak
  (inside the public-data window) that have at least one frame passing ZTF's quality flags.

Writes docs/validation/revalidation/seeding.json (campaign, nights, cones, frames per target).

    .venv/bin/python scripts/seed_revalidation.py [--dry-run]
"""
import argparse
import datetime as dt
import json
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astropy.time import Time

from transient_finder import config as config_module
from transient_finder.config import REPO_ROOT
from transient_finder.ingestion import irsa_client
from transient_finder.quality import quality_problems
from transient_finder.timeline import metadata_epoch

OUT = REPO_ROOT / "docs" / "validation" / "revalidation"
CONE_ARCSEC = 60.0
NIGHT_PAD_H = 0.5
SN_SEARCH_DAYS = 15


def campaign_name(kind: str, ident: str) -> str:
    return f"reval-{kind}-" + ident.replace(" ", "").replace("/", "-").lower()


def night_window(night: str) -> tuple[str, str]:
    d = dt.date.fromisoformat(night)
    return f"{d}T00:00", f"{d + dt.timedelta(days=1)}T00:00"


def neo_plan(t: dict) -> dict:
    truth = json.loads((REPO_ROOT / t["truth_file"]).read_text())
    cones = []
    for night in t["nights"]:
        obs = [o for o in truth["observations"] if o["utc"][:10] == night]
        t0, t1 = min(o["mjd"] for o in obs), max(o["mjd"] for o in obs)
        lo = Time(max(t0 - NIGHT_PAD_H / 24, Time(night).mjd), format="mjd").isot[:16]
        hi = Time(min(t1 + NIGHT_PAD_H / 24, Time(night).mjd + 1), format="mjd").isot[:16]
        cones.append({"night": night, "ra": round(statistics.median(o["ra_deg"] for o in obs), 6),
                      "dec": round(statistics.median(o["dec_deg"] for o in obs), 6), "within": [lo, hi]})
    return {"campaign": campaign_name("neo", t["designation"]), "kind": "neo", "target": t["designation"],
            "window": [night_window(t["nights"][0])[0], night_window(t["nights"][-1])[1]], "cones": cones,
            "truth_file": t["truth_file"]}


def neo_jpl_plan(t: dict) -> dict:
    """A NEO ZTF did not report (user decision 2026-11-01): cones at its JPL position on the frames
    selection found; truth = JPL Horizons at each of those frames' mid-exposure."""
    from transient_finder.ingestion import horizons_client
    frames = [f for n in t["nights"] for f in n["frames"]]
    rows = horizons_client.positions(t["designation"], [f["mid_mjd"] + 2400000.5 for f in frames])
    truth_file = OUT / "truth" / f"neo_jpl_{t['designation'].replace(' ', '_')}.json"
    truth_file.parent.mkdir(parents=True, exist_ok=True)
    vmag = {n["night"]: n["vmag"] for n in t["nights"]}
    obs = [{"utc": Time(f["mid_mjd"], format="mjd").isot[:23], "mjd": f["mid_mjd"], "ra_deg": r["ra_deg"], "dec_deg": r["dec_deg"],
            "mag": vmag.get(Time(f["mid_mjd"], format="mjd").iso[:10]), "band": "V", "obscode": "JPL"} for f, r in zip(frames, rows)]
    truth_file.write_text(json.dumps({"object": t["designation"], "source": f"{horizons_client.HORIZONS_URL} (site I41, at each frame's "
                                      "mid-exposure); ZTF did not report this object to the MPC in the window",
                                      "retrieved_utc": dt.datetime.utcnow().isoformat(timespec="seconds"), "observations": obs}, indent=1))
    cones = []
    for n in t["nights"]:
        fr = n["frames"]
        lo = Time(max(fr[0]["mid_mjd"] - 20 / 1440, Time(n["night"]).mjd), format="mjd").isot[:16]
        hi = Time(min(fr[-1]["mid_mjd"] + 20 / 1440, Time(n["night"]).mjd + 1), format="mjd").isot[:16]
        cones.append({"night": n["night"], "ra": round(statistics.median(f["ra"] for f in fr), 6),
                      "dec": round(statistics.median(f["dec"] for f in fr), 6), "within": [lo, hi]})
    return {"campaign": campaign_name("neo", t["designation"]), "kind": "neo", "truth_source": "jpl", "target": t["designation"],
            "window": [night_window(t["nights"][0]["night"])[0], night_window(t["nights"][-1]["night"])[1]], "cones": cones,
            "truth_file": str(truth_file.relative_to(REPO_ROOT))}


def good_frame(f: dict, q: dict) -> bool:
    if f.get("infobits") in (None, ""):
        return True
    return not quality_problems(int(f["infobits"]), float(f.get("seeing") or 0.0),
                                float(f["maglimit"]) if f.get("maglimit") else None,
                                q.get("max_seeing_arcsec"), q.get("min_maglim"),
                                bool(q.get("allow_bit25_for_astrometry", False)), bool(q.get("allow_bit26_for_astrometry", False)))


def sn_nights(ra: float, dec: float, peak_utc: str, data_end: str, q: dict, n: int) -> tuple[list[str], dict]:
    peak = Time(peak_utc)
    start = (peak - SN_SEARCH_DAYS).iso[:10]
    end = min((peak + SN_SEARCH_DAYS).iso[:10], data_end)
    frames = irsa_client.search_science_frames(ra, dec, start, end)
    per = {}
    for f in frames:
        if good_frame(f, q):
            night = metadata_epoch(f["obsjd"], f["exptime"]).iso[:10]
            per[night] = per.get(night, 0) + 1
    nights = sorted(sorted(per, key=lambda x: (abs(Time(x).mjd + 0.3 - peak.mjd), x))[:n])
    return nights, per


def sn_plan(s: dict, data_end: str, q: dict, n: int) -> dict:
    nights, per = sn_nights(s["ra_deg"], s["dec_deg"], s["bts_peak_utc"], data_end, q, n)
    ra = s["tns"].get("ra_deg", s["ra_deg"])
    dec = s["tns"].get("dec_deg", s["dec_deg"])
    return {"campaign": campaign_name("sn", s["iau_name"]), "kind": "sn", "target": s["iau_name"],
            "window": [night_window(nights[0])[0], night_window(nights[-1])[1]] if nights else None,
            "cones": [{"night": x, "ra": ra, "dec": dec, "within": list(night_window(x))} for x in nights],
            "good_frames_per_night_near_peak": per}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="plan only; do not insert jobs")
    p.add_argument("--max-nights", type=int, default=3)
    p.add_argument("--data-end", default="2026-09-01")
    p.add_argument("--campaigns", nargs="+", help="re-seed only these campaigns (e.g. after a failed seed_jobs run)")
    p.add_argument("--only", choices=("neo", "sn", "neo-jpl"), help="seed one kind; seeding.json keeps the other kind's entries")
    args = p.parse_args()
    q = config_module.load_config().get("quality", {})
    plans = []
    if args.only in (None, "neo"):
        plans += [neo_plan(t) for t in json.loads((OUT / "neo_selection.json").read_text())["selected"]]
    if args.only in (None, "neo-jpl"):
        plans += [neo_jpl_plan(t) for t in json.loads((OUT / "neo_jpl_selection.json").read_text())["selected"]]
    if args.only in (None, "sn"):
        plans += [sn_plan(s, args.data_end, q, args.max_nights) for s in json.loads((OUT / "sn_selection.json").read_text())["selected"]]
    if args.campaigns:
        plans = [pl for pl in plans if pl["campaign"] in args.campaigns]
    for pl in plans:
        if not pl["cones"]:
            print(f"[seed] {pl['campaign']}: no usable ZTF frames near peak - NOT OBSERVABLE")
            pl["seed_output"] = []
            continue
        pl["seed_output"] = []
        for c in pl["cones"]:
            cmd = [sys.executable, "-W", "ignore", str(REPO_ROOT / "scripts" / "seed_jobs.py"), "--campaign", pl["campaign"],
                   "--ra", str(c["ra"]), "--dec", str(c["dec"]), "--radius-arcsec", str(CONE_ARCSEC),
                   "--start", pl["window"][0], "--end", pl["window"][1], "--within", *c["within"]]
            if args.dry_run:
                print(" ".join(cmd[3:]))
                continue
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
            line = [x for x in r.stdout.splitlines() if x.startswith("[jobs]")]
            pl["seed_output"].append({"night": c["night"], "exit": r.returncode, "jobs": line[0] if line else r.stderr[-300:]})
            print(f"[seed] {pl['campaign']} {c['night']}: {line[0] if line else 'FAILED ' + r.stderr[-300:]}")
    if not args.dry_run:
        path = OUT / "seeding.json"
        kept = [pl for pl in (json.loads(path.read_text()) if path.exists() else []) if pl["campaign"] not in {x["campaign"] for x in plans}]
        merged = sorted(kept + plans, key=lambda pl: (pl["kind"] != "neo", pl["campaign"]))
        path.write_text(json.dumps(merged, indent=1))


if __name__ == "__main__":
    main()
