#!/usr/bin/env python
"""S0 mini-research: compare streak detectors on REAL ZTF frames.
- ours: transient_finder.streaks.detect on the difference image (stars subtracted);
- acstools.satdet (STScI, built for HST/ACS): Canny + probabilistic Hough on the science image;
- ZTF's own aircraft/satellite mask (bit 0): evaluated on the real streaks only (it cannot see
  injected ones).
Injected streaks (Gaussian cross-profile of seeing-width x defocus 1-2, length 200-2500 px, peak
S/N per pixel 0.3-5) go into streak-free frames; recall = a detection within 2 deg and 5 px of the
injected line covering >= 50% of its length. False streaks = detections on the same frames
without injection. Writes a JSON report; changes nothing in the DB.

    .venv/bin/python scripts/compare_streak_detectors.py --report docs/validation/streak_detector_comparison.json
"""
import argparse
import json
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from astropy.io import fits

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.streaks import detect as D

PIXSCALE = 1.012


def inject_streak(img, x0, y0, x1, y1, sigma_px, peak):
    p0, p1 = np.array([x0, y0]), np.array([x1, y1])
    L = np.hypot(*(p1 - p0)); u = (p1 - p0) / L
    r = 5 * sigma_px
    xlo, xhi = int(max(min(x0, x1) - r, 0)), int(min(max(x0, x1) + r + 1, img.shape[1]))
    ylo, yhi = int(max(min(y0, y1) - r, 0)), int(min(max(y0, y1) + r + 1, img.shape[0]))
    yy, xx = np.mgrid[ylo:yhi, xlo:xhi]
    t = np.clip((xx - x0) * u[0] + (yy - y0) * u[1], 0, L)
    d = np.hypot(xx - x0 - t * u[0], yy - y0 - t * u[1])
    img[ylo:yhi, xlo:xhi] += (peak * np.exp(-d ** 2 / (2 * sigma_px ** 2))).astype(img.dtype)


def matches(det_segments, inj):
    """det_segments: list of ((x0,y0),(x1,y1)) 0-indexed; inj: dict with 0-indexed ends."""
    p0, p1 = np.array([inj["x0"], inj["y0"]]), np.array([inj["x1"], inj["y1"]])
    L = np.hypot(*(p1 - p0)); u = (p1 - p0) / L; n = np.array([-u[1], u[0]])
    ang = np.degrees(np.arctan2(u[1], u[0])) % 180
    covered = np.zeros(int(L) + 1, dtype=bool)
    for a, b in det_segments:
        a, b = np.array(a, float), np.array(b, float)
        da = np.degrees(np.arctan2(*(b - a)[::-1])) % 180
        dd = abs(da - ang) % 180
        if min(dd, 180 - dd) > 2.0 or max(abs((a - p0) @ n), abs((b - p0) @ n)) > 5.0:
            continue
        t0, t1 = sorted([(a - p0) @ u, (b - p0) @ u])
        covered[max(int(t0), 0):max(min(int(t1) + 1, len(covered)), 0)] = True
    return covered.mean() >= 0.5


def ours(diff, seeing_px, cfg):
    return [((s["x0"] - 1, s["y0"] - 1), (s["x1"] - 1, s["y1"] - 1)) for s in D.detect(diff, seeing_px, cfg)], \
        D.detect(diff, seeing_px, {**cfg, "min_line_snr": None, "max_width_seeing": None})


def satdet(science_path):
    from acstools.satdet import _detsat_one
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _detsat_one(str(science_path), 0)
    return [((r[0][0], r[0][1]), (r[1][0], r[1][1])) for r in np.asarray(res)] if len(res) else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--per-frame", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261031)
    args = parser.parse_args()
    config = config_module.load_config()
    cfg = config["streaks"]
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    jobs = conn.execute("SELECT j.*, (SELECT diff_image_path FROM candidates WHERE job_id = j.id LIMIT 1) AS diff "
                        "FROM jobs j WHERE status = 'detected' AND mask_path IS NOT NULL ORDER BY id").fetchall()
    clean = [j for j in jobs if not (fits.getdata(j["mask_path"]).astype(np.int64) & 1).any()]
    real = [j for j in jobs if (fits.getdata(j["mask_path"]).astype(np.int64) & 1).any()]
    sample = [clean[i] for i in np.linspace(0, len(clean) - 1, min(args.frames, len(clean))).round().astype(int)]
    rng = np.random.default_rng(args.seed)
    work = Path(tempfile.mkdtemp(prefix="tf_streak_", dir=config["storage"]["raw_data_root"]))
    rec = {"ours": {"injected": [], "false": [], "runtime_s": []}, "satdet": {"injected": [], "false": [], "runtime_s": []}}
    rejected_by_cuts = []
    try:
        for j in sample:
            diff = fits.getdata(j["diff"]).astype(np.float32)
            sci_hdu = fits.open(j["raw_fits_path"])[0]
            sci = sci_hdu.data.astype(np.float32)
            seeing = float(sci_hdu.header["SEEING"]) / PIXSCALE
            valid = (diff != D.HOTPANTS_FILL) & np.isfinite(diff)
            sig_d = D.robust_sigma(diff[valid][::50]); sig_s = D.robust_sigma(sci[np.isfinite(sci)][::50])
            t = time.time(); segs, raw = ours(diff, seeing, cfg); rec["ours"]["runtime_s"].append(time.time() - t)
            rec["ours"]["false"].append(len(segs))
            rejected_by_cuts += [{"job": j["id"], "width_seeing": s["width_seeing"], "line_snr": s["line_snr"], "kind": "no_injection"} for s in raw]
            fits.writeto(work / "sci.fits", sci, header=sci_hdu.header, overwrite=True)
            t = time.time(); rec["satdet"]["false"].append(len(satdet(work / "sci.fits"))); rec["satdet"]["runtime_s"].append(time.time() - t)
            injected = []
            d2, s2 = diff.copy(), sci.copy()
            for _ in range(args.per_frame):
                L, ang = rng.uniform(200, 2500), rng.uniform(0, 180)
                cx, cy = rng.uniform(300, diff.shape[1] - 300), rng.uniform(300, diff.shape[0] - 300)
                u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
                a = np.clip(np.array([cx, cy]) - u * L / 2, 0, np.array(diff.shape[::-1]) - 1)
                b = np.clip(np.array([cx, cy]) + u * L / 2, 0, np.array(diff.shape[::-1]) - 1)
                snr = float(np.exp(rng.uniform(np.log(0.3), np.log(5.0))))
                width = seeing / 2.3548 * rng.uniform(1.0, 2.0)
                inj = {"x0": a[0], "y0": a[1], "x1": b[0], "y1": b[1], "snr_px": snr, "width_sigma_px": width, "job": j["id"],
                       "length_px": float(np.hypot(*(b - a)))}
                inject_streak(d2, *a, *b, width, snr * sig_d)
                inject_streak(s2, *a, *b, width, snr * sig_s)
                injected.append(inj)
            segs, raw = ours(d2, seeing, cfg)
            fits.writeto(work / "sci.fits", s2, header=sci_hdu.header, overwrite=True)
            sat = satdet(work / "sci.fits")
            for inj in injected:
                rec["ours"]["injected"].append({**inj, "found": bool(matches(segs, inj))})
                rec["satdet"]["injected"].append({**inj, "found": bool(matches(sat, inj))})
                hit = [s for s in raw if matches([((s["x0"] - 1, s["y0"] - 1), (s["x1"] - 1, s["y1"] - 1))], inj)]
                if hit:
                    rejected_by_cuts.append({"job": j["id"], "width_seeing": hit[0]["width_seeing"], "line_snr": hit[0]["line_snr"],
                                             "kind": "injected", "snr_px": inj["snr_px"]})
            print(f"[streaks] job {j['id']}: ours false {rec['ours']['false'][-1]}, satdet false {rec['satdet']['false'][-1]}")
        real_out = []
        for j in real:
            diff = fits.getdata(j["diff"]).astype(np.float32)
            hdr = fits.getheader(j["raw_fits_path"])
            ztf = fits.getdata(j["mask_path"]).astype(np.int64) & 1
            st = D.detect(diff, float(hdr["SEEING"]) / PIXSCALE, cfg)
            covered = [float((ztf[D.footprint(diff.shape, s, 4)] > 0).mean()) for s in st]
            real_out.append({"job": j["id"], "ours": [{"length_px": round(s["length_px"]), "angle_deg": round(s["angle_deg"], 1),
                                                         "width_seeing": s["width_seeing"], "line_snr": s["line_snr"],
                                                         "fraction_in_ztf_bit0": round(c, 2)} for s, c in zip(st, covered)],
                             "satdet_segments": len(satdet(Path(j["raw_fits_path"]))), "ztf_bit0_pixels": int(ztf.sum())})
    finally:
        shutil.rmtree(work, ignore_errors=True)
    summary = {}
    for name, r in rec.items():
        inj = r["injected"]
        bins = [(0.3, 0.7), (0.7, 1.5), (1.5, 3.0), (3.0, 5.0)]
        summary[name] = {"recall_by_peak_snr_per_px": {f"{lo}-{hi}": round(float(np.mean([x["found"] for x in inj if lo <= x["snr_px"] < hi])), 3)
                                                       for lo, hi in bins if any(lo <= x["snr_px"] < hi for x in inj)},
                         "recall_all": round(float(np.mean([x["found"] for x in inj])), 3),
                         "false_streaks_per_frame": round(float(np.mean(r["false"])), 2),
                         "runtime_s_per_frame": round(float(np.mean(r["runtime_s"])), 2)}
    report = {"frames": [j["id"] for j in sample], "config": cfg, "summary": summary, "real_streak_frames": real_out,
              "width_snr_of_raw_detections": rejected_by_cuts, "records": rec}
    args.report.write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(summary, indent=1))
    for r in real_out:
        print("[streaks] real", r["job"], "ours:", r["ours"], "satdet segments:", r["satdet_segments"])


if __name__ == "__main__":
    main()
