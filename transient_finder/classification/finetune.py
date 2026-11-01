"""H4: fine-tune braai on our own frames, split BY FRAME (no frame in both training and test),
fixed seeds, and compare with the pretrained model on the held-out frames. Deployed only if it is
better there (the caller decides from the returned metrics).

Classes:
- real : candidates auto-labelled 'real' (position+motion match to a known object / MPC truth)
         plus fake point sources injected into the science AND difference images of training
         frames with the frame's own empirical PSF (the template is untouched, as for a genuine
         new source) - real examples alone number ~100;
- bogus: candidates auto-labelled 'bogus' (H1 unambiguous rejections).
The decisive held-out metric is the operational one: real known objects vs everything else that
passed H1 on the held-out frames (AUC, and real kept at equal numbers of other candidates kept).
"""
import json
import random
from pathlib import Path

import numpy as np
from astropy.io import fits

from transient_finder.classification.cutouts import build_triplet
from transient_finder.evaluation.measure import auc
from transient_finder.filtering import calibration, metrics


def split_frames(job_ids: list[int], test_every: int) -> tuple[set, set]:
    """Deterministic frame split: every test_every-th frame (in id order) is held out."""
    ids = sorted(job_ids)
    test = set(ids[i] for i in range(0, len(ids), test_every))
    return set(ids) - test, test


def frame_triplets(conn, job, psf_fn, n_inject: int, rng: np.random.Generator, bogus_per_frame: int, pyrng: random.Random):
    """(triplets, labels, kinds, candidate_ids) for one frame."""
    c0 = conn.execute("SELECT * FROM candidates WHERE job_id = ? LIMIT 1", (job["id"],)).fetchone()
    sci = fits.getdata(c0["science_image_path"]).astype(np.float32)
    tmpl = fits.getdata(c0["template_image_path"]).astype(np.float32)
    diff = fits.getdata(c0["diff_image_path"]).astype(np.float32)
    header = fits.getheader(c0["science_image_path"])
    X, y, kind, ids = [], [], [], []
    for r in conn.execute("SELECT id, x_image, y_image, auto_label FROM candidates WHERE job_id = ? AND auto_label = 'real'", (job["id"],)):
        X.append(build_triplet(sci, tmpl, diff, r["x_image"], r["y_image"])); y.append(1); kind.append("real"); ids.append(r["id"])
    bog = conn.execute("SELECT id, x_image, y_image FROM candidates WHERE job_id = ? AND auto_label = 'bogus'", (job["id"],)).fetchall()
    for r in pyrng.sample(bog, min(bogus_per_frame, len(bog))):
        X.append(build_triplet(sci, tmpl, diff, r["x_image"], r["y_image"])); y.append(0); kind.append("bogus"); ids.append(r["id"])
    if n_inject:
        psf = psf_fn(job, header)
        valid = (diff != metrics.HOTPANTS_FILL_VALUE) & np.isfinite(diff)
        sigma = float(1.4826 * np.median(np.abs(diff[valid] - np.median(diff[valid]))))
        frame = metrics.FrameData(diff=diff, science=sci, template=tmpl, mask=None, cr_mask=None, seeing_px=3.0)
        existing = np.array([(r[0], r[1]) for r in conn.execute("SELECT x_image, y_image FROM candidates WHERE job_id = ?", (job["id"],))])
        s2, d2, placed, tries = sci.copy(), diff.copy(), [], 0
        while len(placed) < n_inject and tries < 200 * n_inject:
            tries += 1
            px, py = rng.uniform(80, sci.shape[1] - 80), rng.uniform(80, sci.shape[0] - 80)
            if frame.invalid_distance[int(py) - 1, int(px) - 1] < 80:
                continue
            if len(existing) and np.min(np.hypot(existing[:, 0] - px, existing[:, 1] - py)) < 40:
                continue
            if placed and np.min(np.hypot(*(np.array(placed) - (px, py)).T)) < 80:
                continue
            flux = calibration.flux_for_snr(float(np.exp(rng.uniform(np.log(5), np.log(50)))), sigma, psf)
            calibration.add_source(s2, psf, px, py, flux)
            calibration.add_source(d2, psf, px, py, flux)
            placed.append((px, py))
        for px, py in placed:
            X.append(build_triplet(s2, tmpl, d2, px, py)); y.append(1); kind.append("injected"); ids.append(None)
    return X, y, kind, ids


def operational_eval(conn, model_score, test_jobs: set, batch_build) -> dict:
    """On held-out frames: real known objects (auto 'real') vs every other H1-passed candidate."""
    pos, neg = [], []
    for jid in sorted(test_jobs):
        rows = conn.execute("SELECT id, x_image, y_image, auto_label FROM candidates WHERE job_id = ? AND "
                            "(auto_label = 'real' OR rejection_reason = '')", (jid,)).fetchall()
        if not rows:
            continue
        X = batch_build(jid, rows)
        s = model_score(X)
        for r, v in zip(rows, s):
            (pos if r["auto_label"] == "real" else neg).append(float(v))
    pos, neg = np.array(pos), np.array(neg)
    out = {"n_real": int(pos.size), "n_rest": int(neg.size), "auc": auc(pos, neg)}
    for frac in (0.01, 0.05):  # real kept when only this fraction of the rest is kept
        if neg.size and pos.size:
            thr = float(np.quantile(neg, 1 - frac))
            out[f"real_kept_at_rest_{frac}"] = round(float(np.mean(pos > thr)), 3)
    return out


def save_model(model, out_dir: Path, info: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "d6_m7.architecture.json").write_text(model.to_json())
    model.save_weights(str(out_dir / "weights.h5"))
    (out_dir / "metrics.json").write_text(json.dumps(info, indent=1, default=float))
