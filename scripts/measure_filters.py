#!/usr/bin/env python
"""H2: measure every H1 filter and braai on a campaign's truth (MPC target astrometry + SkyBoT
known objects). Reports what each filter removes and every truth object it would lose.

    .venv/bin/python scripts/measure_filters.py --campaign phaethon-2021-01 \
        --mpc-truth docs/validation/phaethon_2021_01_ground_truth.json --report docs/validation/h2_phaethon.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.evaluation import measure, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--mpc-truth", type=Path, help="MPC ground-truth JSON of the campaign target")
    parser.add_argument("--no-known-objects", action="store_true", help="do not use SkyBoT known objects as truth")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    campaign = db.get_campaign(conn, args.campaign)
    if campaign is None:
        sys.exit(f"no campaign {args.campaign!r}")
    sets = {}
    if args.mpc_truth:
        sets["mpc"] = truth.mpc_truth(conn, args.mpc_truth, campaign["id"])
    if not args.no_known_objects:
        sets["known_objects"] = truth.known_object_truth(conn, campaign["id"])
    combined = {}
    for s in sets.values():
        combined.update(s)
    out = {"campaign": args.campaign, "truth_sets": {k: len(v) for k, v in sets.items()},
           "combined": measure.filter_report(conn, campaign["id"], combined),
           "per_truth_set": {k: measure.filter_report(conn, campaign["id"], v) for k, v in sets.items()}}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(out, indent=1))
    c = out["combined"]
    print(f"[measure_filters] {args.campaign}: {c['candidates']} candidates, {c['passed']} pass all filters "
          f"({c['trail_candidates']} trail candidates); truth {c['truth_passed']}/{c['truth_total']} kept")
    for name, f in c["per_filter"].items():
        print(f"  {name:17s} removes {f['removed']:6d} ({f['removed_fraction']}) only-this {f['removed_only_by_this_filter']:6d}"
              f"  truth lost: {f['truth_lost'] or 'none'}")
    print(f"  braai: {json.dumps(c['braai'])}")
    print(f"[measure_filters] report: {args.report}")


if __name__ == "__main__":
    main()
