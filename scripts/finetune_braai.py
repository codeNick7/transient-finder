#!/usr/bin/env python
"""H4: fine-tune braai on our frames, split BY FRAME, fixed seeds; compare with the pretrained model
on the held-out frames (operational test: real known objects vs every other H1-passed candidate).
The model is saved under models/braai_ft/<version>/ with its metrics; it is DEPLOYED (config
classification.model_dir) only with --deploy-if-better AND only if it beats pretrained there.

    .venv/bin/python scripts/finetune_braai.py --version v1 --deploy-if-better
"""
import argparse
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from astropy.io import fits

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.classification import finetune as F
from transient_finder.classification.braai_client import load_model, score_cutouts
from transient_finder.classification.cutouts import build_triplet
from transient_finder.config import REPO_ROOT
from transient_finder.trails import run as trail_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--test-every", type=int, default=3, help="every Nth frame (id order) is held out")
    parser.add_argument("--inject-per-frame", type=int, default=60)
    parser.add_argument("--bogus-per-frame", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20261031)
    parser.add_argument("--deploy-if-better", action="store_true")
    args = parser.parse_args()

    import tensorflow as tf
    random.seed(args.seed); np.random.seed(args.seed); tf.random.set_seed(args.seed)
    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    jobs = conn.execute("SELECT * FROM jobs WHERE status = 'detected' ORDER BY id").fetchall()
    train_ids, test_ids = F.split_frames([j["id"] for j in jobs], args.test_every)
    val_ids = set(sorted(train_ids)[::5])                       # validation frames inside the training side
    fit_ids = train_ids - val_ids
    rng, pyrng = np.random.default_rng(args.seed), random.Random(args.seed)
    work = Path(tempfile.mkdtemp(prefix="tf_ft_", dir=config["storage"]["raw_data_root"]))
    psf_cache = {}

    def psf_fn(job, header):
        if job["id"] not in psf_cache:
            psf_cache[job["id"]] = trail_run.frame_psf(Path(job["raw_fits_path"]), header, work)
        return psf_cache[job["id"]]

    data = {"fit": ([], [], []), "val": ([], [], []), "test": ([], [], [])}
    try:
        for j in jobs:
            part = "test" if j["id"] in test_ids else "val" if j["id"] in val_ids else "fit"
            X, y, kind, _ = F.frame_triplets(conn, j, psf_fn, args.inject_per_frame, rng, args.bogus_per_frame, pyrng)
            data[part][0].extend(X); data[part][1].extend(y); data[part][2].extend(kind)
            print(f"[finetune] job {j['id']} -> {part}: {len(X)} examples ({sum(y)} real/injected)", flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    arr = {k: (np.array(v[0], dtype=np.float32), np.array(v[1], dtype=np.float32), np.array(v[2])) for k, v in data.items()}
    for k, (X, y, kind) in arr.items():
        print(f"[finetune] {k}: {len(y)} examples, real {int(y.sum())} (of which injected {int((kind == 'injected').sum())})")

    pre = load_model()
    model = load_model()
    import tf_keras
    model.compile(optimizer=tf_keras.optimizers.Adam(args.learning_rate), loss="binary_crossentropy", metrics=["accuracy"])
    Xf, yf, _ = arr["fit"]
    w = {0: len(yf) / (2 * max((yf == 0).sum(), 1)), 1: len(yf) / (2 * max((yf == 1).sum(), 1))}
    hist = model.fit(Xf, yf, validation_data=arr["val"][:2], epochs=args.epochs, batch_size=64, class_weight=w, verbose=2,
                     callbacks=[tf_keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])

    def builder(job_id, rows):
        c0 = conn.execute("SELECT * FROM candidates WHERE job_id = ? LIMIT 1", (job_id,)).fetchone()
        s, t, d = (fits.getdata(c0[k]).astype(np.float32) for k in ("science_image_path", "template_image_path", "diff_image_path"))
        return np.stack([build_triplet(s, t, d, r["x_image"], r["y_image"]) for r in rows])

    Xt, yt, kt = arr["test"]
    results = {}
    for name, m in (("pretrained", pre), ("finetuned", model)):
        st = score_cutouts(m, Xt)
        inj = kt == "injected"
        results[name] = {
            "test_injected_vs_bogus_auc": F.auc(st[inj], st[yt == 0]),
            "test_injected_recall_at_0.5": float(np.mean(st[inj] >= 0.5)) if inj.any() else None,
            "test_bogus_kept_at_0.5": float(np.mean(st[yt == 0] >= 0.5)),
            "operational_heldout": F.operational_eval(conn, lambda X: score_cutouts(m, X), test_ids, builder),
        }
        print(f"[finetune] {name}: {json.dumps(results[name])}")
    op_pre, op_ft = results["pretrained"]["operational_heldout"], results["finetuned"]["operational_heldout"]
    better = (op_ft["auc"] is not None and op_pre["auc"] is not None and op_ft["auc"] > op_pre["auc"]
              and op_ft.get("real_kept_at_rest_0.01", 0) >= op_pre.get("real_kept_at_rest_0.01", 0))
    out_dir = REPO_ROOT / "models" / "braai_ft" / args.version
    info = {"version": args.version, "seed": args.seed, "args": vars(args), "split": {"fit": sorted(fit_ids), "val": sorted(val_ids),
            "test": sorted(test_ids)}, "history": {k: [float(x) for x in v] for k, v in hist.history.items()},
            "results": results, "beats_pretrained_on_heldout": bool(better)}
    F.save_model(model, out_dir, info)
    print(f"[finetune] saved {out_dir}; beats pretrained on held-out frames: {better}")
    if args.deploy_if_better and better:
        print("[finetune] DEPLOY: set classification.model_dir in config to", out_dir)


if __name__ == "__main__":
    main()
