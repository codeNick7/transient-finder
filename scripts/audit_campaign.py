#!/usr/bin/env python
"""Timeline audit (amendment T4): report every record violating the campaign time rules.
Read-only. Exit code 1 if any violation (or any job without a campaign), 0 if clean.

Example:
    .venv/bin/python scripts/audit_campaign.py --campaign phaethon-2021-01
    .venv/bin/python scripts/audit_campaign.py --all
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transient_finder import audit
from transient_finder import config as config_module
from transient_finder import db


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--campaign")
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()

    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    max_age = config["satellites"]["max_tle_age_days"]

    if args.all:
        campaigns = conn.execute("SELECT * FROM campaigns ORDER BY id").fetchall()
    else:
        row = db.get_campaign(conn, args.campaign)
        if row is None:
            sys.exit(f"[audit] no campaign named {args.campaign!r}")
        campaigns = [row]

    dirty = False
    orphans = audit.jobs_without_campaign(conn)
    if orphans:
        dirty = True
        print(f"[audit] {len(orphans)} job(s) belong to NO campaign: {orphans[:10]}")

    for c in campaigns:
        print(f"[audit] campaign {c['name']!r} [{c['start_utc']}, {c['end_utc']})")
        result = audit.audit_campaign(conn, c["id"], max_age)
        for rule in audit.RULES:
            ids = result[rule]
            dirty |= bool(ids)
            print(f"  {'OK  ' if not ids else 'FAIL'} {rule}: {len(ids)}"
                  + (f"  e.g. {ids[:5]}" if ids else ""))

    print("[audit] CLEAN" if not dirty else "[audit] VIOLATIONS FOUND")
    sys.exit(1 if dirty else 0)


if __name__ == "__main__":
    main()
