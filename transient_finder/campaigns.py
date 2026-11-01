"""Campaign = sky region (list of cones) + UTC time window [start, end). Amendment section T."""
import json
import sqlite3

from transient_finder import db
from transient_finder.timeline import TimelineViolation, TimeWindow


def ensure_campaign(conn: sqlite3.Connection, name: str, window: TimeWindow,
                    cone: dict | None = None) -> sqlite3.Row:
    """Create the campaign, or verify an existing one has exactly this window (a campaign's
    timeline can't silently change under data already collected for it). Appends `cone`
    ({"ra", "dec", "radius_arcsec"}) to the region if not already present."""
    row = db.get_campaign(conn, name)
    if row is None:
        conn.execute("INSERT INTO campaigns (name, start_utc, end_utc) VALUES (?, ?, ?)",
                     (name, window.start_iso, window.end_iso))
    else:
        existing = db.campaign_window(row)
        if existing.start != window.start or existing.end != window.end:
            raise TimelineViolation(
                f"campaign {name!r} already has window [{existing.start_iso}, {existing.end_iso}); "
                f"refusing to reuse it with [{window.start_iso}, {window.end_iso})")
    if cone is not None:
        row = db.get_campaign(conn, name)
        region = json.loads(row["region_json"])
        if cone not in region:
            region.append(cone)
            conn.execute("UPDATE campaigns SET region_json = ? WHERE id = ?",
                         (json.dumps(region), row["id"]))
    conn.commit()
    return db.get_campaign(conn, name)
