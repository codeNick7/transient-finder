#!/usr/bin/env python
"""H3: automatic labels for one or more campaigns, then a stratified review queue for the dashboard,
and the current agreement between the user's labels and the automatic ones.

    .venv/bin/python scripts/auto_label.py --campaign phaethon-2021-01 \
        --mpc-truth phaethon-2021-01=docs/validation/phaethon_2021_01_ground_truth.json \
        --campaign yr4-2024-validation --mpc-truth yr4-2024-validation=docs/validation/2024_yr4_ground_truth.json \
        --queue-size 300 --seed 20261031
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transient_finder import config as config_module
from transient_finder import db, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", action="append", required=True)
    parser.add_argument("--mpc-truth", action="append", default=[], help="CAMPAIGN=path to its MPC ground-truth JSON")
    parser.add_argument("--queue-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261031)
    parser.add_argument("--rebuild-queue", action="store_true",
                        help="replace these campaigns' review queue (default: keep an existing one, so a review in progress is "
                             "not reshuffled)")
    args = parser.parse_args()
    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    truth_paths = {}
    for item in args.mpc_truth:
        name, path = item.split("=", 1)
        truth_paths.setdefault(name, []).append(Path(path))
    ids = []
    for name in args.campaign:
        c = db.get_campaign(conn, name)
        if c is None:
            sys.exit(f"no campaign {name!r}")
        ids.append(c["id"])
        print(f"[auto_label] {name}: {labels.auto_label_campaign(conn, c['id'], truth_paths.get(name, []))}")
    existing = conn.execute(f"SELECT COUNT(*) FROM review_queue q JOIN candidates c ON c.id = q.candidate_id JOIN jobs j "
                            f"ON j.id = c.job_id WHERE j.campaign_id IN ({','.join(map(str, ids))})").fetchone()[0]
    if existing and not args.rebuild_queue:
        print(f"[auto_label] review queue kept ({existing} candidates; --rebuild-queue to replace)")
    else:
        print(f"[auto_label] review queue: {json.dumps(labels.build_review_queue(conn, ids, args.queue_size, args.seed))}")
    print(f"[auto_label] user vs automatic labels: {json.dumps(labels.agreement(conn))}")


if __name__ == "__main__":
    main()
