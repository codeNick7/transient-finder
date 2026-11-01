#!/usr/bin/env python
"""Calibrate the H1 thresholds ZTF does not publish by injecting fake point sources and trails
into our REAL difference images and re-detecting them with the pipeline's own SExtractor setup
(transient_finder/filtering/calibration.py). Writes a JSON report with, per frame and pooled, the
cut that keeps --keep of the recovered genuine sources. Nothing in the DB is changed; the values
are copied into config/project_config.yaml by hand, with this report as their source.

    .venv/bin/python scripts/calibrate_filters.py --report docs/validation/filter_calibration.json
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from astropy.io import fits

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.detection import hotpants, sextractor
from transient_finder.filtering import calibration, metrics

ZTF_PIXSCALE_ARCSEC = 1.012
MIN_SEPARATION_PX = 40        # injected sources never overlap each other
CLEAR_OF_EXISTING_PX = 15     # nor sit on an existing detection
MATCH_PX = {"point": 2.0, "trail": 3.0}


def detect(image_path: Path, catalog: Path, header: fits.Header):
    return sextractor.run_sextractor(image_path, catalog, gain=float(header["GAIN"]), saturate=float(header["SATURATE"]),
                                     mag_zeropoint=float(header["MAGZP"]), seeing_fwhm=float(header["SEEING"]))


def calibrate_frame(conn, job, workdir: Path, rng, n_point: int, n_trail: int) -> list[dict]:
    c0 = conn.execute("SELECT * FROM candidates WHERE job_id = ? LIMIT 1", (job["id"],)).fetchone()
    header = fits.getheader(c0["science_image_path"])
    science = fits.getdata(c0["science_image_path"]).astype(np.float32)
    diff = fits.getdata(c0["diff_image_path"]).astype(np.float32)
    template = fits.getdata(c0["template_image_path"]).astype(np.float32)
    seeing_px = float(header["SEEING"]) / float(header.get("PIXSCALE", ZTF_PIXSCALE_ARCSEC))

    stars = detect(Path(c0["science_image_path"]), workdir / "science.cat", header)
    ok = (stars["FLAGS"] == 0) & (stars["CLASS_STAR"] >= 0.9)
    psf = calibration.empirical_psf(science, [(float(s["X_IMAGE"]), float(s["Y_IMAGE"])) for s in stars[ok]
                                              if science[int(round(s["Y_IMAGE"])) - 1, int(round(s["X_IMAGE"])) - 1]
                                              < 0.5 * float(header["SATURATE"])])
    valid = (diff != hotpants.HOTPANTS_FILL_VALUE) & np.isfinite(diff)
    med = float(np.median(diff[valid]))
    sigma = float(1.4826 * np.median(np.abs(diff[valid] - med)))

    frame = metrics.FrameData(diff=diff, science=science, template=template, mask=None, cr_mask=None, seeing_px=seeing_px)
    existing = np.array([(r["x_image"], r["y_image"]) for r in conn.execute(
        "SELECT x_image, y_image FROM candidates WHERE job_id = ?", (job["id"],))])
    placed: list[tuple[float, float]] = []
    sources = []
    ny, nx = diff.shape
    attempts = 0
    while len(sources) < n_point + n_trail and attempts < 200 * (n_point + n_trail):
        attempts += 1
        x, y = rng.uniform(60, nx - 60), rng.uniform(60, ny - 60)
        if frame.invalid_distance[int(y) - 1, int(x) - 1] < 60:
            continue
        if len(existing) and np.min(np.hypot(existing[:, 0] - x, existing[:, 1] - y)) < CLEAR_OF_EXISTING_PX:
            continue
        if placed and np.min(np.hypot(*(np.array(placed) - (x, y)).T)) < MIN_SEPARATION_PX:
            continue
        kind = "point" if len(sources) < n_point else "trail"
        if kind == "point":
            kernel, length, angle = psf, 0.0, 0.0
            snr = float(np.exp(rng.uniform(np.log(5.0), np.log(50.0))))
        else:
            length, angle = float(rng.uniform(5, 40)), float(rng.uniform(0, 180))
            kernel = calibration.trail_kernel(psf, length, angle)
            snr = float(np.exp(rng.uniform(np.log(10.0), np.log(60.0))))
        sources.append({"kind": kind, "x": x, "y": y, "snr_injected": snr, "length_px": length, "angle_deg": angle,
                        "flux": calibration.flux_for_snr(snr, sigma, kernel), "kernel": kernel})
        placed.append((x, y))

    injected = diff.copy()
    for s in sources:
        calibration.add_source(injected, s["kernel"], s["x"], s["y"], s["flux"])
    inj_path = workdir / "injected_diff.fits"
    fits.writeto(inj_path, injected, header=fits.getheader(c0["diff_image_path"]), overwrite=True)
    found = detect(inj_path, workdir / "injected.cat", header)
    fx, fy = np.array(found["X_IMAGE"], dtype=float), np.array(found["Y_IMAGE"], dtype=float)
    frame_inj = metrics.FrameData(diff=injected, science=science, template=template, mask=None, cr_mask=None, seeing_px=seeing_px)
    out = []
    for s in sources:
        d = np.hypot(fx - s["x"], fy - s["y"])
        i = int(np.argmin(d)) if len(d) else -1
        rec = {k: s[k] for k in ("kind", "x", "y", "snr_injected", "length_px", "angle_deg")}
        rec.update(job_id=job["id"], seeing_px=seeing_px, recovered=bool(i >= 0 and d[i] <= MATCH_PX[s["kind"]]))
        if rec["recovered"]:
            r = found[i]
            cand = {"x_image": float(r["X_IMAGE"]), "y_image": float(r["Y_IMAGE"]), "flux_auto": float(r["FLUX_AUTO"]),
                    "fluxerr_auto": float(r["FLUXERR_AUTO"]), "a_image": float(r["A_IMAGE"]), "b_image": float(r["B_IMAGE"]),
                    "fwhm_image": float(r["FWHM_IMAGE"])}
            m = metrics.candidate_metrics(cand, frame_inj)
            rec.update({k: m[k] for k in ("nneg", "sumrat", "snr", "elong", "fwhm", "fwhm_ratio", "b_ratio", "nbad")},
                       flags=int(r["FLAGS"]))
        out.append(rec)
    return out


def summarise(records: list[dict], keep: float, min_snr: float) -> dict:
    pts = [r for r in records if r["kind"] == "point" and r["recovered"] and r["snr"] >= min_snr]
    trs = [r for r in records if r["kind"] == "trail" and r["recovered"] and r["snr"] >= min_snr]
    col = lambda rows, k: np.array([r[k] for r in rows], dtype=float)
    both = pts + trs
    summary = {
        "n_injected": {"point": sum(r["kind"] == "point" for r in records), "trail": sum(r["kind"] == "trail" for r in records)},
        "n_recovered_snr_ok": {"point": len(pts), "trail": len(trs)},
        "keep_fraction": keep,
        "min_sumrat": calibration.threshold_report(col(both, "sumrat"), keep, "min"),
        "max_nneg": calibration.threshold_report(col(both, "nneg"), keep, "max"),
        "min_fwhm_ratio": calibration.threshold_report(col(pts, "fwhm_ratio"), keep, "min"),
        "max_trail_b_ratio": calibration.threshold_report(col(trs, "b_ratio"), keep, "max"),
        "point_b_ratio_p99": calibration.threshold_report(col(pts, "b_ratio"), 0.99, "max"),
        "point_fraction_elong_gt_1.6": float(np.mean(col(pts, "elong") > 1.6)),
        "point_fraction_fwhm_gt_7px": float(np.mean(col(pts, "fwhm") > 7.0)),
    }
    for kind in ("point", "trail"):
        rows = [r for r in records if r["kind"] == kind]
        bins = [5, 7, 10, 15, 25, 60]
        summary[f"{kind}_recovery_by_injected_snr"] = {
            f"{lo}-{hi}": round(float(np.mean([r["recovered"] for r in rows if lo <= r["snr_injected"] < hi])), 3)
            for lo, hi in zip(bins[:-1], bins[1:]) if any(lo <= r["snr_injected"] < hi for r in rows)}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--campaign", action="append", help="limit to these campaigns (default: all)")
    parser.add_argument("--n-point", type=int, default=150)
    parser.add_argument("--n-trail", type=int, default=50)
    parser.add_argument("--keep", type=float, default=0.99, help="fraction of genuine sources each cut keeps")
    parser.add_argument("--seed", type=int, default=20261031)
    args = parser.parse_args()
    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    sql = "SELECT j.* FROM jobs j JOIN campaigns c ON c.id = j.campaign_id WHERE j.status = 'detected'"
    params = []
    if args.campaign:
        sql += f" AND c.name IN ({','.join('?' * len(args.campaign))})"
        params = args.campaign
    jobs = conn.execute(sql + " ORDER BY j.id", params).fetchall()
    rng = np.random.default_rng(args.seed)
    workdir = Path(tempfile.mkdtemp(prefix="tf_calibration_", dir=config["storage"]["raw_data_root"]))
    records, failures = [], {}
    try:
        for job in jobs:
            try:
                rows = calibrate_frame(conn, job, workdir, rng, args.n_point, args.n_trail)
            except ValueError as exc:      # e.g. too few PSF stars: reported, not hidden
                failures[job["id"]] = str(exc)
                continue
            records += rows
            rec = sum(r["recovered"] for r in rows)
            print(f"[calibrate] job {job['id']}: {rec}/{len(rows)} injected sources recovered")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    cfg = config["filtering"]
    report = {"seed": args.seed, "jobs": [j["id"] for j in jobs], "failures": failures,
              "pooled": summarise(records, args.keep, cfg["min_snr"]),
              "per_campaign": {}, "records": records}
    by_campaign = {}
    for j in jobs:
        name = conn.execute("SELECT name FROM campaigns WHERE id = ?", (j["campaign_id"],)).fetchone()[0]
        by_campaign.setdefault(name, set()).add(j["id"])
    for name, ids in by_campaign.items():
        rows = [r for r in records if r["job_id"] in ids]
        if rows:
            report["per_campaign"][name] = summarise(rows, args.keep, cfg["min_snr"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(report["pooled"], indent=1))
    print(f"[calibrate] failures: {failures or 'none'}; report: {args.report}")


if __name__ == "__main__":
    main()
