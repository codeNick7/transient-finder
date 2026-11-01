#!/usr/bin/env python
"""README figures (plan revalidation_2026-11-01, D3), every number read from the DB or the
validation JSON in docs/validation/ - nothing typed in by hand. Writes docs/images/*.png and
docs/images/figures.json (the numbers behind each figure).

    .venv/bin/python scripts/make_figures.py
"""
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.config import REPO_ROOT
from transient_finder.evaluation import truth as truth_mod

IMG = REPO_ROOT / "docs" / "images"
VAL = REPO_ROOT / "docs" / "validation"
# reference palette (dataviz skill, light mode): categorical slots 1-3, text inks, surface
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
TIER_COLORS = {"confirmed": S3, "likely": S1, "weak": S2, "not_recovered": "#9a9893", "not_observable": "#d3d2cd"}


def style():
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "legend.frameon": False})


def save(fig, name):
    IMG.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[make_figures] docs/images/{name}")


def campaign_truth(conn, name, mpc_file):
    cid = db.get_campaign(conn, name)["id"]
    t = truth_mod.mpc_truth(conn, VAL / mpc_file, cid)
    t.update({k: v for k, v in truth_mod.known_object_truth(conn, cid).items() if k not in t})
    return cid, t


def funnel(conn, cid, truth):
    rows = conn.execute("SELECT c.id, c.rejection_reason, c.rb_score FROM candidates c JOIN jobs j ON j.id = c.job_id WHERE j.campaign_id = ?",
                        (cid,)).fetchall()
    in_tr = {r[0] for r in conn.execute("SELECT m.candidate_id FROM tracklet_members m JOIN tracklets t ON t.id = m.tracklet_id "
                                        "WHERE t.campaign_id = ? AND t.kind = 'intra_night'", (cid,))}
    in_hi = {r[0] for r in conn.execute("SELECT m.candidate_id FROM tracklet_members m JOIN tracklets t ON t.id = m.tracklet_id "
                                        "WHERE t.campaign_id = ? AND t.kind = 'intra_night' AND t.confidence = 'high'", (cid,))}
    all_ids = {r["id"] for r in rows}
    passed = {r["id"] for r in rows if r["rejection_reason"] == ""}
    stages = [("all detections", all_ids), ("pass artefact filters", passed), ("in a within-night tracklet", passed & in_tr),
              ("in a braai-'high' tracklet", passed & in_hi)]
    return [{"stage": s, "candidates": len(ids), "real_kept": len(ids & set(truth)), "real_total": len(truth)} for s, ids in stages], rows, in_hi, in_tr


def fig_funnel(data):
    fig, axes = plt.subplots(1, len(data), figsize=(7.5 * len(data), 3.4), squeeze=False)
    for ax, (title, st) in zip(axes[0], data.items()):
        y = np.arange(len(st))[::-1]
        ax.barh(y, [s["candidates"] for s in st], color=S1, height=0.55)
        ax.set_xscale("log")
        ax.set_yticks(y, [s["stage"] for s in st])
        for yi, s in zip(y, st):
            ax.text(s["candidates"] * 1.15, yi, f"{s['candidates']:,}  ·  real kept {s['real_kept']}/{s['real_total']}",
                    va="center", fontsize=9, color=INK)
        ax.set_xlim(1, max(s["candidates"] for s in st) * 25)
        ax.set_title(title, loc="left", fontweight="normal", color=INK2)
        ax.set_xlabel("candidates (log scale)")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Review load: from every difference-image detection to what a person needs to look at", x=0.02, y=1.04,
                 ha="left", fontweight="bold")
    save(fig, "funnel.png")


def fig_with_without_ml(conn, cid, truth, rows, in_hi, in_tr, title):
    """Same detections, four ways to decide what a person reviews: real objects kept vs other
    detections left to review (two panels: two measures, never one dual axis)."""
    passed = {r["id"]: r for r in rows if r["rejection_reason"] == ""}
    t = set(truth)
    ways = [("artefact filters only", set(passed)),
            ("+ braai ≥ 0.5 on each detection", {i for i, r in passed.items() if r["rb_score"] is not None and r["rb_score"] >= 0.5}),
            ("+ within-night linking", set(passed) & in_tr),
            ("+ linking + braai on the tracklet", set(passed) & in_hi)]
    res = [{"way": w, "real_kept": len(ids & t), "real_total": len(t), "others": len(ids - t)} for w, ids in ways]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.2), sharey=True)
    y = np.arange(len(res))[::-1]
    colors = [S1, S2, S1, S2]
    a1.barh(y, [r["real_kept"] / r["real_total"] for r in res], color=colors, height=0.55)
    for yi, r in zip(y, res):
        a1.text(r["real_kept"] / r["real_total"] + 0.02, yi, f"{r['real_kept']}/{r['real_total']}", va="center", fontsize=9)
    a1.set_xlim(0, 1.15)
    a1.set_yticks(y, [r["way"] for r in res])
    a1.set_title("real-object detections kept (higher is better)", loc="left", fontweight="normal", color=INK2)
    a2.barh(y, [max(r["others"], 0.5) for r in res], color=colors, height=0.55)
    a2.set_xscale("log")
    a2.set_xlim(0.5, max(r["others"] for r in res) * 8)
    for yi, r in zip(y, res):
        a2.text(max(r["others"], 0.5) * 1.2, yi, f"{r['others']:,}", va="center", fontsize=9)
    a2.set_title("other detections left to review (lower is better, log)", loc="left", fontweight="normal", color=INK2)
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
    a2.legend([plt.Rectangle((0, 0), 1, 1, color=S1), plt.Rectangle((0, 0), 1, 1, color=S2)], ["without braai", "with braai (CNN)"],
              loc="lower right", fontsize=9)
    fig.suptitle(title, x=0.02, y=1.05, ha="left", fontweight="bold")
    save(fig, "with_without_ml.png")
    return res


def fig_finetune():
    m = json.loads((REPO_ROOT / "models" / "braai_ft" / "v1" / "metrics.json").read_text())["results"]
    labels = ["injected-source recall\n(braai ≥ 0.5, held-out frames)", "operational AUC\n(real objects vs rest)",
              "real objects kept when\n1% of the rest is kept"]
    vals = {k: [m[k]["test_injected_recall_at_0.5"], m[k]["operational_heldout"]["auc"], m[k]["operational_heldout"]["real_kept_at_rest_0.01"]]
            for k in ("pretrained", "finetuned")}
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    x = np.arange(3)
    for off, (k, c, lab) in zip((-0.19, 0.19), (("pretrained", S1, "braai d6_m7 (ZTF production)"), ("finetuned", S2, "fine-tuned v1 (our frames)"))):
        bars = ax.bar(x + off, vals[k], width=0.36, color=c, label=lab)
        for b, v in zip(bars, vals[k]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.12)
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    ax.set_title("Fine-tuning braai on our own frames: better on injections, not on the real-object AUC", loc="left")
    ax.grid(axis="x", visible=False)
    save(fig, "braai_finetune.png")
    return {k: dict(zip(("injected_recall", "operational_auc", "real_kept_at_1pct"), v)) for k, v in vals.items()}


def fig_revalidation(results):
    kinds = [("neo", "20 recent NEOs"), ("sn", "20 bright supernovae")]
    order = ["confirmed", "likely", "weak", "not_recovered", "not_observable"]
    fig, ax = plt.subplots(figsize=(9, 2.6))
    for yi, (k, lab) in enumerate(kinds[::-1]):
        left = 0
        for t in order:
            n = sum(1 for r in results if r["kind"] == k and r["tier"] == t)
            if n:
                ax.barh(yi, n, left=left, color=TIER_COLORS[t], edgecolor=SURF, linewidth=2, height=0.6)
                ax.text(left + n / 2, yi, str(n), ha="center", va="center", fontsize=10, color=INK)
            left += n
    ax.set_yticks([0, 1], [lab for _, lab in kinds[::-1]])
    ax.set_xlim(0, 20)
    ax.set_xlabel("objects")
    handles = [plt.Rectangle((0, 0), 1, 1, color=TIER_COLORS[t]) for t in order]
    ax.legend(handles, [t.replace("_", " ") for t in order], ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.32), fontsize=9)
    ax.set_title("Re-validation of 40 published objects: does the pipeline find them on its own?", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "revalidation_tiers.png")


def fig_astrometry(results):
    neo = [r for r in results if r["kind"] == "neo"]
    mpc = [f["sep_arcsec"] for r in neo for f in r.get("per_frame", []) if f.get("candidate_id") and f.get("sep_arcsec") is not None]
    jpl = [f["sep_jpl_arcsec"] for r in neo for f in r.get("per_frame", []) if f.get("candidate_id") and f.get("sep_jpl_arcsec") is not None]
    sn = [f["sep_arcsec"] for r in results if r["kind"] == "sn" for f in r.get("per_frame", []) if f.get("candidate_id")]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(0, 3, 31)
    for vals, c, lab in ((mpc, S1, f"NEO vs published positions: MPC (JPL for the 5 unreported) (n={len(mpc)})"), (jpl, S2, f"NEO vs JPL orbit (n={len(jpl)})"),
                         (sn, S3, f"SN vs TNS position (n={len(sn)})")):
        if vals:
            ax.hist(vals, bins=bins, histtype="step", lw=2, color=c, label=f"{lab}, median {np.median(vals):.2f}\"")
    ax.axvline(1.0, color=INK2, lw=1, ls="--")
    ax.text(1.03, ax.get_ylim()[1] * 0.92, "1\" check", color=INK2, fontsize=9)
    ax.set_xlabel("offset of our detection (arcsec)")
    ax.set_ylabel("detections")
    ax.legend(fontsize=9)
    ax.set_title("Astrometry of every recovered detection", loc="left")
    save(fig, "revalidation_astrometry.png")
    return {"neo_mpc_median": float(np.median(mpc)) if mpc else None, "neo_jpl_median": float(np.median(jpl)) if jpl else None,
            "sn_median": float(np.median(sn)) if sn else None, "n": [len(mpc), len(jpl), len(sn)]}


def main():
    style()
    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    out = {}
    funnels = {}
    # (the YR4 field has one frame per night and its target is a single trail: no within-night tracklets to show)
    for name, f, title in (("phaethon-2021-01", "phaethon_2021_01_ground_truth.json", "(3200) Phaethon campaign: 7 nights, 34 frames"),):
        cid, t = campaign_truth(conn, name, f)
        st, rows, in_hi, in_tr = funnel(conn, cid, t)
        funnels[title] = st
        if name == "phaethon-2021-01":
            out["with_without_ml"] = fig_with_without_ml(conn, cid, t, rows, in_hi, in_tr,
                                                         "Phaethon campaign: what braai adds on top of the classical steps")
    fig_funnel(funnels)
    out["funnel"] = funnels
    out["finetune"] = fig_finetune()
    res_path = VAL / "revalidation" / "results.json"
    if res_path.exists():
        results = json.loads(res_path.read_text())
        fig_revalidation(results)
        out["astrometry"] = fig_astrometry(results)
        out["tiers"] = {k: {t: sum(1 for r in results if r["kind"] == k and r["tier"] == t) for t in TIER_COLORS} for k in ("neo", "sn")}
    (IMG / "figures.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
