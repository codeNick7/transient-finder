#!/usr/bin/env python
"""Run a campaign end to end (amendment A10): download -> detect -> classify -> streaks -> stars ->
filters -> trails -> link -> SkyBoT -> cross-reference -> satellite identification -> labels -> audit.
Resumable and idempotent (each stage skips work already done); one run per campaign at a time
(lock file); logs in logs/<campaign>.log (rotated); every stage recorded in the `runs` table.

    .venv/bin/python scripts/run_pipeline.py --campaign phaethon-2021-01
    .venv/bin/python scripts/run_pipeline.py --campaign phaethon-2021-01 --from filter
    .venv/bin/python scripts/run_pipeline.py --campaign phaethon-2021-01 --soak   # run twice, compare
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transient_finder import config as config_module
from transient_finder import db, pipeline
from transient_finder.config import REPO_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--from", dest="start", choices=pipeline.STAGES, default=pipeline.STAGES[0])
    parser.add_argument("--only", choices=pipeline.STAGES, action="append", help="run only these stages")
    parser.add_argument("--force", action="store_true", help="re-do per-frame streak and trail measurements")
    parser.add_argument("--soak", action="store_true", help="run twice and verify the second run changes nothing (A10.4)")
    parser.add_argument("--mpc-truth", action="append", default=[], metavar="PATH",
                        help="extra MPC ground-truth file for this campaign (in addition to config validation.mpc_truth)")
    args = parser.parse_args()
    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    campaign = db.get_campaign(conn, args.campaign)
    if campaign is None:
        sys.exit(f"no campaign {args.campaign!r}")
    stages = args.only or list(pipeline.STAGES[pipeline.STAGES.index(args.start):])
    mpc = {k: [str(REPO_ROOT / v) for v in (vs if isinstance(vs, list) else [vs])]
           for k, vs in (config.get("validation", {}).get("mpc_truth") or {}).items()}
    if args.mpc_truth:
        mpc.setdefault(args.campaign, []).extend(str(Path(p).resolve()) for p in args.mpc_truth)
    log_root = REPO_ROOT / config.get("pipeline", {}).get("log_dir", "logs")
    try:
        first = pipeline.run(conn, campaign, stages, log_root, mpc, force=args.force)
        print(f"[run_pipeline] {args.campaign}: {pipeline.describe(first)}")
        if args.soak and all(r["status"] == "ok" for r in first):
            before = pipeline.content_signature(conn, campaign["id"])
            second = pipeline.run(conn, campaign, stages, log_root, mpc)
            after = pipeline.content_signature(conn, campaign["id"])
            changed = {k: (before[k], after[k]) for k in before if before[k] != after[k]}
            print(f"[run_pipeline] soak second run: {pipeline.describe(second)}")
            print(f"[run_pipeline] soak: {'UNCHANGED' if not changed else 'CHANGED ' + json.dumps(changed, default=str)}")
            if changed:
                sys.exit(1)
    except pipeline.Locked as exc:
        sys.exit(f"[run_pipeline] {exc}")
    if any(r["status"] != "ok" for r in first):
        sys.exit(1)


if __name__ == "__main__":
    main()
