#!/usr/bin/env python
"""Run the pipeline on every re-validation campaign (plan revalidation_2026-11-01, R2.3): first all
downloads (network-bound, one pass over every pending job), then each campaign's stages through
scripts/run_pipeline.py (resumable, so a re-run continues where it stopped). A failed campaign is
recorded and the next one runs. Timings go to docs/validation/revalidation/run_log.json.

Stage 'identify' (naming satellite streaks from Space-Track history) is skipped by default: each
new night needs its own full element-set history download (Space-Track allows < 300 requests/h and
asks for each window once) and the names are not used by the re-validation - streaks are still
detected and removed by the 'streaks' and 'filter' stages. --with-identify runs it.

    .venv/bin/python scripts/run_revalidation_campaigns.py [--only reval-neo-2026mv1 ...]
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transient_finder import pipeline
from transient_finder.config import REPO_ROOT

OUT = REPO_ROOT / "docs" / "validation" / "revalidation"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", help="campaign names (default: every seeded one)")
    p.add_argument("--with-identify", action="store_true")
    p.add_argument("--skip-download", action="store_true")
    args = p.parse_args()
    plans = [pl for pl in json.loads((OUT / "seeding.json").read_text()) if pl["cones"]]
    if args.only:
        plans = [pl for pl in plans if pl["campaign"] in args.only]
    log_path = OUT / "run_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    py = [sys.executable, "-u", "-W", "ignore"]
    if not args.skip_download:
        t0 = time.time()
        r = subprocess.run(py + [str(REPO_ROOT / "scripts" / "download_pending.py")], cwd=str(REPO_ROOT))
        log["_download"] = {"exit": r.returncode, "seconds": round(time.time() - t0, 1)}
        log_path.write_text(json.dumps(log, indent=1))
        print(f"[reval-run] download: exit {r.returncode} in {log['_download']['seconds']} s", flush=True)
    stages = [s for s in pipeline.STAGES if s != "download" and (args.with_identify or s != "identify")]
    for i, pl in enumerate(plans, 1):
        cmd = py + [str(REPO_ROOT / "scripts" / "run_pipeline.py"), "--campaign", pl["campaign"]]
        for s in stages:
            cmd += ["--only", s]
        if pl.get("truth_file"):
            cmd += ["--mpc-truth", str(REPO_ROOT / pl["truth_file"])]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
        log[pl["campaign"]] = {"exit": r.returncode, "seconds": round(time.time() - t0, 1),
                               "tail": (r.stdout + r.stderr)[-600:]}
        log_path.write_text(json.dumps(log, indent=1))
        print(f"[reval-run] {i}/{len(plans)} {pl['campaign']}: exit {r.returncode} in {log[pl['campaign']]['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
