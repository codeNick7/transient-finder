#!/usr/bin/env python
"""Link a campaign (amendment A6): within-night tracklets for every night from the H1-passed
candidates, cross-night arcs, then digest2 on both. Idempotent: an unchanged config re-links
nothing; --force re-links anyway.

    .venv/bin/python scripts/link_campaign.py --campaign phaethon-2021-01
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.linking import run
from transient_finder.scoring.store import score_and_store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = config_module.load_config()
    cfg = config["linking"]
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    campaign = db.get_campaign(conn, args.campaign)
    if campaign is None:
        sys.exit(f"no campaign {args.campaign!r}")
    nights = [r[0] for r in conn.execute("SELECT DISTINCT night FROM jobs WHERE campaign_id = ? AND status = 'detected' "
                                         "ORDER BY night", (campaign["id"],))]
    new = []
    for night in nights:
        try:
            r = run.link_night(conn, campaign, night, cfg, force=args.force)
        except run.InputsNotReady as exc:
            print(f"[link_campaign] night {night}: REFUSED - {exc}")
            continue
        new += r.pop("tracklet_ids", [])
        print(f"[link_campaign] {r}")
    a = run.link_arcs(conn, campaign, cfg, force=args.force)
    new += a.pop("arc_ids", [])
    print(f"[link_campaign] arcs: {a}")
    s = score_and_store(conn, new, config["digest2"]["obscode"], config["digest2"]["neo_score_threshold"])
    print(f"[link_campaign] digest2: {s}")


if __name__ == "__main__":
    main()
