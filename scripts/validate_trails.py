#!/usr/bin/env python
"""H5.3: inject trails of known length, angle and flux (the frame's empirical PSF swept along a
line) into REAL difference images, then run the real chain - SExtractor, H1 metrics and filter
rules, trail merging and photometry (transient_finder/trails/run.measure_frame) - and compare.
Reports recovery by length, length/angle bias, and flux error of the stadium photometry versus
SExtractor MAG_AUTO of the brightest fragment. Writes a JSON report; changes nothing in the DB.

    .venv/bin/python scripts/validate_trails.py --report docs/validation/trail_validation.json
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
from transient_finder.filtering import calibration, filters, metrics
from transient_finder.trails import run as trail_run

PIXSCALE = 1.012


def validate_frame(conn, job, workdir, rng, n, cfg_f, cfg_t):
    c0 = conn.execute("SELECT * FROM candidates WHERE job_id = ? LIMIT 1", (job["id"],)).fetchone()
    header = fits.getheader(c0["science_image_path"])
    science = fits.getdata(c0["science_image_path"]).astype(np.float32)
    diff = fits.getdata(c0["diff_image_path"]).astype(np.float32)
    template = fits.getdata(c0["template_image_path"]).astype(np.float32)
    seeing_px = float(header["SEEING"]) / float(header.get("PIXSCALE", PIXSCALE))
    psf = trail_run.frame_psf(Path(c0["science_image_path"]), header, workdir)
    valid = (diff != hotpants.HOTPANTS_FILL_VALUE) & np.isfinite(diff)
    med = float(np.median(diff[valid]))
    sigma = float(1.4826 * np.median(np.abs(diff[valid] - med)))
    frame0 = metrics.FrameData(diff=diff, science=science, template=template, mask=None, cr_mask=None, seeing_px=seeing_px)
    existing = np.array([(r["x_image"], r["y_image"]) for r in conn.execute("SELECT x_image, y_image FROM candidates WHERE job_id = ?", (job["id"],))])
    ny, nx = diff.shape
    injected, placed, tries = [], [], 0
    while len(injected) < n and tries < 400 * n:
        tries += 1
        x, y = rng.uniform(100, nx - 100), rng.uniform(100, ny - 100)
        if frame0.invalid_distance[int(y) - 1, int(x) - 1] < 100:
            continue
        if len(existing) and np.min(np.hypot(existing[:, 0] - x, existing[:, 1] - y)) < 30:
            continue
        if placed and np.min(np.hypot(*(np.array(placed) - (x, y)).T)) < 140:
            continue
        L, ang = float(rng.uniform(5, 60)), float(rng.uniform(-90, 90))
        k = calibration.trail_kernel(psf, L, ang)
        snr = float(np.exp(rng.uniform(np.log(15), np.log(80))))
        injected.append({"x": x, "y": y, "length_px": L, "theta_deg": ang, "snr": snr,
                         "flux": calibration.flux_for_snr(snr, sigma, k), "kernel": k})
        placed.append((x, y))
    img = diff.copy()
    for s in injected:
        calibration.add_source(img, s["kernel"], s["x"], s["y"], s["flux"])
    path = workdir / "inj.fits"
    fits.writeto(path, img, header=fits.getheader(c0["diff_image_path"]), overwrite=True)
    found = sextractor.run_sextractor(path, workdir / "inj.cat", gain=float(header["GAIN"]), saturate=float(header["SATURATE"]),
                                      mag_zeropoint=float(header["MAGZP"]), seeing_fwhm=float(header["SEEING"]))
    frame = metrics.FrameData(diff=img, science=science, template=template, mask=None, cr_mask=None, seeing_px=seeing_px)
    cands = []
    for r in found:
        c = {"x_image": float(r["X_IMAGE"]), "y_image": float(r["Y_IMAGE"]), "flux_auto": float(r["FLUX_AUTO"]),
             "fluxerr_auto": float(r["FLUXERR_AUTO"]), "a_image": float(r["A_IMAGE"]), "b_image": float(r["B_IMAGE"]),
             "theta_image": float(r["THETA_IMAGE"]), "fwhm_image": float(r["FWHM_IMAGE"]), "flags": int(r["FLAGS"]),
             "mag_auto": float(r["MAG_AUTO"])}
        m = metrics.candidate_metrics(c, frame)
        m.update(bright_star_g=None, bright_star_sep_arcsec=None)
        c["reasons"], c["trail"] = filters.evaluate(m, c["flags"], cfg_f)
        cands.append(c)
    excluded = set(cfg_t["exclude_reasons"])
    order = sorted(range(len(cands)), key=lambda i: -cands[i]["flux_auto"])
    pool = [cands[i] for i in order if not (set(cands[i]["reasons"]) & excluded)]
    seeds = [i for i, c in enumerate(pool) if c["trail"] and not c["reasons"]]
    trails = trail_run.measure_frame(pool, seeds, img, header, psf, cfg_t)
    zp = float(header["MAGZP"])
    out = []
    for s in injected:
        rec = {k: s[k] for k in ("x", "y", "length_px", "theta_deg", "snr", "flux")}
        rec.update(job_id=job["id"], seeing_px=seeing_px)
        tol = max(3.0, 0.25 * s["length_px"])
        near = [t for t in trails if np.hypot(t["x"] - s["x"], t["y"] - s["y"]) <= tol]
        rec["recovered"] = bool(near)
        if near:
            t = min(near, key=lambda t: np.hypot(t["x"] - s["x"], t["y"] - s["y"]))
            d = (t["theta_deg"] - s["theta_deg"]) % 180
            rec.update(length_meas=t["length_px"], angle_err=float(min(d, 180 - d)), n_fragments=t["n_fragments"],
                       flux_ratio=t["flux"] / s["flux"], mag_err=(t["mag"] - (-2.5 * np.log10(s["flux"]) + zp)) if t["mag"] else None,
                       auto_mag_err=pool[t["members"][0]]["mag_auto"] - (-2.5 * np.log10(s["flux"]) + zp))
        else:  # why not: nearest detection's fate
            dd = [np.hypot(c["x_image"] - s["x"], c["y_image"] - s["y"]) for c in cands]
            if dd and min(dd) <= tol:
                c = cands[int(np.argmin(dd))]
                rec["nearest_reasons"], rec["nearest_trail_flag"] = c["reasons"], c["trail"]
            else:
                rec["nearest_reasons"] = "not detected"
        out.append(rec)
    return out


def summarise(recs):
    bins = [5, 10, 20, 30, 45, 60]
    s = {"n": len(recs), "recovered_by_length": {}, "length_ratio_median_by_length": {}}
    for lo, hi in zip(bins[:-1], bins[1:]):
        r = [x for x in recs if lo <= x["length_px"] < hi]
        if not r:
            continue
        s["recovered_by_length"][f"{lo}-{hi}"] = round(float(np.mean([x["recovered"] for x in r])), 3)
        got = [x["length_meas"] / x["length_px"] for x in r if x["recovered"]]
        if got:
            s["length_ratio_median_by_length"][f"{lo}-{hi}"] = round(float(np.median(got)), 3)
    # "recovered" = a trail found at the right place; "full" = also its length within 25% (a long
    # faint trail is often found only in pieces: right position and angle, wrong length/rate)
    s["full_length_recovery_by_length_and_snr"] = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        for s_lo, s_hi in ((0, 30), (30, 1e9)):
            r = [x for x in recs if lo <= x["length_px"] < hi and s_lo <= x["snr"] < s_hi]
            if r:
                full = sum(1 for x in r if x["recovered"] and abs(x["length_meas"] / x["length_px"] - 1) <= 0.25)
                s["full_length_recovery_by_length_and_snr"][f"{lo}-{hi}px snr{'<30' if s_lo == 0 else '>=30'}"] = round(full / len(r), 3)
    ok = [x for x in recs if x["recovered"]]
    if ok:
        s["angle_err_deg_median_p90"] = [round(float(np.percentile([x["angle_err"] for x in ok], q)), 2) for q in (50, 90)]
        s["stadium_mag_err_median_p16_p84"] = [round(float(np.percentile([x["mag_err"] for x in ok if x["mag_err"] is not None], q)), 3) for q in (50, 16, 84)]
        s["mag_auto_err_median_p16_p84"] = [round(float(np.percentile([x["auto_mag_err"] for x in ok], q)), 3) for q in (50, 16, 84)]
        s["fragments_mean_by_length"] = {k: round(float(np.mean([x["n_fragments"] for x in ok if lo <= x["length_px"] < hi])), 2)
                                         for k, (lo, hi) in ((f"{a}-{b}", (a, b)) for a, b in zip(bins[:-1], bins[1:]))
                                         if any(lo <= x["length_px"] < hi for x in ok)}
    miss = [x for x in recs if not x["recovered"]]
    reasons = {}
    for x in miss:
        key = x.get("nearest_reasons")
        key = key if isinstance(key, str) else (";".join(key) or ("passed, not a trail" if not x.get("nearest_trail_flag") else "trail flag but not merged"))
        reasons[key] = reasons.get(key, 0) + 1
    s["missed_why"] = reasons
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--n-per-frame", type=int, default=40)
    parser.add_argument("--frames", type=int, default=20, help="evenly spaced sample of detected frames")
    parser.add_argument("--seed", type=int, default=20261031)
    args = parser.parse_args()
    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    jobs = conn.execute("SELECT * FROM jobs WHERE status = 'detected' ORDER BY id").fetchall()
    jobs = [jobs[i] for i in np.linspace(0, len(jobs) - 1, min(args.frames, len(jobs))).round().astype(int)]
    rng = np.random.default_rng(args.seed)
    workdir = Path(tempfile.mkdtemp(prefix="tf_trailval_", dir=config["storage"]["raw_data_root"]))
    recs = []
    try:
        for job in jobs:
            r = validate_frame(conn, job, workdir, rng, args.n_per_frame, config["filtering"], config["trails"])
            recs += r
            print(f"[validate_trails] job {job['id']}: {sum(x['recovered'] for x in r)}/{len(r)} recovered")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    report = {"seed": args.seed, "jobs": [j["id"] for j in jobs], "summary": summarise(recs), "records": recs}
    args.report.write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(report["summary"], indent=1))


if __name__ == "__main__":
    main()
