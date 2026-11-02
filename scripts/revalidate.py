#!/usr/bin/env python
"""Assess every re-validation campaign (plan revalidation_2026-11-01, R3) after the pipeline has run
on it: tier + score + every check, side by side with the published record. NEO astrometry is
compared with the MPC-published positions AND with JPL Horizons at each frame's mid-exposure.
Writes the revalidation_results table and docs/validation/revalidation/results.{json,csv}.

    .venv/bin/python scripts/revalidate.py
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.config import REPO_ROOT
from transient_finder.evaluation import revalidation as R
from transient_finder.ingestion import horizons_client

OUT = REPO_ROOT / "docs" / "validation" / "revalidation"


def jpl_positions(conn, campaign_id, designation):
    jobs = conn.execute("SELECT id, epoch_mid_mjd FROM jobs WHERE campaign_id = ? AND status = 'detected' AND epoch_mid_mjd IS NOT NULL",
                        (campaign_id,)).fetchall()
    if not jobs:
        return {}, None
    try:
        rows = horizons_client.positions(designation, [j["epoch_mid_mjd"] + 2400000.5 for j in jobs])
    except Exception as exc:                       # recorded, never silently dropped
        return {}, f"{type(exc).__name__}: {exc}"[:300]
    return {j["id"]: r for j, r in zip(jobs, rows)}, None


def _fmt(v, nd=2):
    return "—" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def markdown_table(results: list[dict]) -> str:
    """The README tables (generated - never typed by hand)."""
    def check(r, name):
        return next((c for c in r["checks"] if c["check"] == name), None)

    mark = {True: "✓", False: "✗", None: "n/a"}
    neo = [r for r in results if r["kind"] == "neo"]
    sn = [r for r in results if r["kind"] == "sn"]
    out = ["**NEOs** (published: MPC-accepted ZTF astrometry; JPL orbit class / H)\n",
           "| # | object | class, H | ZTF obs (nights) | tier | score | found | offset MPC / JPL | tracklet | digest2 | braai med |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(neo, key=lambda r: r["published"]["rank"]):
        p, a = r["published"], (check(r, "astrometry") or {}).get("value") or {}
        rec, d2, br, mv = check(r, "recovered"), check(r, "digest2_neo"), check(r, "braai_real"), check(r, "motion_detected")
        ztf = "not reported (JPL orbit)" if p.get("astrometry_reference") else f"{p.get('n_i41_obs')} ({p.get('n_i41_nights')})"
        out.append(f"| {p['rank']} | {r['target']} | {p.get('orbit_class')}, {p.get('H')} | {ztf} | "
                   f"**{r['tier']}** | {_fmt(r['score'], 0)} | {rec['value'] if rec else '—'} | "
                   f"{_fmt(a.get('mpc'))}″ / {_fmt(a.get('jpl'))}″ | {mark[mv['passed']] if mv else '—'} | "
                   f"{_fmt(d2['value'], 0) if d2 else '—'} | {_fmt(br['value']) if br else '—'} |")
    out += ["\n**Supernovae** (published: ZTF Bright Transient Survey peak; TNS type / redshift)\n",
            "| # | object | type, z | BTS peak (date) | tier | score | found | offset | our brightest − peak | persistent | braai med |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(sn, key=lambda r: r["published"]["rank"]):
        p = r["published"]
        rec, ast, ph, per, br = (check(r, n) for n in ("recovered", "astrometry", "photometry_vs_peak", "persistent_fixed_position", "braai_real"))
        out.append(f"| {p['rank']} | {r['target']} | {p.get('type')}, {p.get('redshift') or '—'} | {p.get('bts_peak_mag'):.2f} ({p.get('bts_peak_utc', '')[:10]}) | "
                   f"**{r['tier']}** | {_fmt(r['score'], 0)} | {rec['value'] if rec else '—'} | {_fmt(ast['value']) if ast else '—'}″ | "
                   f"{_fmt(ph['value']) if ph else '—'} | {mark[per['passed']] if per else '—'} | {_fmt(br['value']) if br else '—'} |")
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.parse_args()
    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    plans = json.loads((OUT / "seeding.json").read_text())
    neo = {t["designation"]: t for t in json.loads((OUT / "neo_selection.json").read_text())["selected"]}
    jpl_path = OUT / "neo_jpl_selection.json"
    neo_jpl = {t["designation"]: t for t in json.loads(jpl_path.read_text())["selected"]} if jpl_path.exists() else {}
    sne = {s["iau_name"]: s for s in json.loads((OUT / "sn_selection.json").read_text())["selected"]}
    results = []
    for pl in plans:
        camp = db.get_campaign(conn, pl["campaign"])
        if pl.get("truth_source") == "jpl":
            pub = neo_jpl[pl["target"]]
            published = {"rank": len(neo) + pub["rank"], "designation": pub["designation"], "pha": pub["pha"],
                         "n_i41_obs": 0, "n_i41_nights": 0, "nights": [n["night"] for n in pub["nights"]],
                         "min_v": pub["min_v"], "truth_file": pl["truth_file"], "orbit_class": pub["sbdb"]["class"],
                         "H": pub["sbdb"]["H"], "first_obs": pub["sbdb"]["first_obs"],
                         "astrometry_reference": "JPL Horizons orbit (ZTF did not report this object to the MPC)"}
        elif pl["kind"] == "neo":
            pub = neo[pl["target"]]
            published = {k: pub[k] for k in ("rank", "designation", "pha", "n_i41_nights", "n_i41_obs", "median_i41_mag", "nights", "truth_file")} \
                | {"orbit_class": pub["sbdb"]["class"], "H": pub["sbdb"]["H"], "first_obs": pub["sbdb"]["first_obs"]}
        else:
            pub = sne[pl["target"]]
            published = {k: pub[k] for k in ("rank", "ztf_id", "iau_name", "ra_deg", "dec_deg", "bts_peak_utc", "bts_peak_mag", "bts_peak_filter", "tns_url")} \
                | {"type": pub["tns"].get("type"), "redshift": pub["tns"].get("redshift"), "host": pub["tns"].get("hostname"),
                   "discovery_utc": pub["tns"].get("discoverydate"), "discovery_mag": pub["tns"].get("discoverymag")}
        if camp is None:
            r = {"kind": pl["kind"], "target": pl["target"], "tier": "not_observable", "score": None, "checks": [],
                 "note": "no ZTF frames passing quality near the published epoch - campaign not created"}
        elif pl["kind"] == "neo":
            jpl, err = jpl_positions(conn, camp["id"], pl["target"])
            r = R.assess_neo(conn, camp["id"], REPO_ROOT / pl["truth_file"], jpl)
            r["jpl_error"] = err
        else:
            ra, dec = pl["cones"][0]["ra"], pl["cones"][0]["dec"]
            r = R.assess_sn(conn, camp["id"], ra, dec, pl["target"], pub["bts_peak_mag"], pub.get("bts_peak_filter"))
        r["campaign"], r["published"] = pl["campaign"], published
        results.append(r)
        if camp is not None:
            conn.execute("INSERT OR REPLACE INTO revalidation_results (campaign_id, kind, target, tier, score, published_json, result_json) "
                         "VALUES (?, ?, ?, ?, ?, ?, ?)", (camp["id"], r["kind"], r["target"], r["tier"], r["score"],
                                                          json.dumps(published), json.dumps(r, default=str)))
        print(f"[revalidate] {pl['campaign']:32s} {r['tier']:14s} score {r['score']}")
    conn.commit()
    (OUT / "results.json").write_text(json.dumps(results, indent=1, default=str))
    rows = [R.flatten(r) | {"published_rank": r["published"]["rank"]} for r in results]
    keys = sorted({k for row in rows for k in row}, key=lambda k: (k not in ("kind", "target", "campaign", "tier", "score"), k))
    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (OUT / "results.md").write_text(markdown_table(results))
    readme = REPO_ROOT / "README.md"
    text = readme.read_text()
    start, end = "<!-- results:start (generated by scripts/revalidate.py) -->\n", "<!-- results:end -->"
    if start in text and end in text:      # the README's table is this file, never a hand-edited copy
        head, rest = text.split(start, 1)
        readme.write_text(head + start + markdown_table(results).rstrip() + "\n" + end + rest.split(end, 1)[1])
    tiers = {}
    for r in results:
        tiers.setdefault(r["kind"], {}).setdefault(r["tier"], 0)
        tiers[r["kind"]][r["tier"]] += 1
    print(f"[revalidate] {json.dumps(tiers)}")


if __name__ == "__main__":
    main()
