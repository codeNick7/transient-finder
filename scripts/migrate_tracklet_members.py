#!/usr/bin/env python
"""One-time, idempotent backfill of tracklet_members (amendment A1.3) from the legacy JSON
tracklets.candidate_ids column. Refuses - changing nothing - if ANY referenced candidate id no
longer exists (risk #16: such a tracklet is already broken and must be re-linked, not
silently half-migrated). Back up the DB first.

    .venv/bin/python scripts/migrate_tracklet_members.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transient_finder import config as config_module
from transient_finder import db


def main():
    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)

    pending = conn.execute(
        "SELECT id, candidate_ids FROM tracklets t WHERE NOT EXISTS "
        "(SELECT 1 FROM tracklet_members m WHERE m.tracklet_id = t.id)").fetchall()
    existing = {r[0] for r in conn.execute("SELECT id FROM candidates")}
    dangling = {t["id"]: sorted(set(json.loads(t["candidate_ids"])) - existing) for t in pending}
    dangling = {k: v for k, v in dangling.items() if v}
    if dangling:
        sys.exit(f"[migrate_tracklet_members] REFUSED: {len(dangling)} tracklet(s) reference missing "
                 f"candidates, e.g. {dict(list(dangling.items())[:3])} - delete and re-link them first")

    for t in pending:
        db.add_tracklet_members(conn, t["id"], sorted(set(json.loads(t["candidate_ids"]))))
    conn.commit()
    total = conn.execute("SELECT COUNT(*) FROM tracklet_members").fetchone()[0]
    print(f"[migrate_tracklet_members] backfilled {len(pending)} tracklet(s); {total} member row(s) total")


if __name__ == "__main__":
    main()
