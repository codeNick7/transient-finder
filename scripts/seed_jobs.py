#!/usr/bin/env python
"""Seed the jobs table with ZTF science frames for one campaign: a sky cone plus a UTC time
window D1:T1 -> D2:T2 (half-open). Only frames whose MID-EXPOSURE falls inside the window are
kept (amendment section T); re-running with another cone adds it to the same campaign, but the
window must match the campaign's existing one.

Example (Phaethon validation campaign, amendment A5.1):
    .venv/bin/python scripts/seed_jobs.py --campaign phaethon-2021-01 \\
        --ra 328.0199 --dec 1.5828 --radius-arcsec 300 \\
        --start 2021-01-04T00:00 --end 2021-01-18T00:00
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import astropy.units as u

from transient_finder import campaigns
from transient_finder import config as config_module
from transient_finder import db
from transient_finder.ingestion import alerce_client, irsa_client
from transient_finder.quality import quality_problems
from transient_finder.timeline import TimeWindow, metadata_epoch

# obsdate (IRSA's search column) is ~start of exposure, so a frame whose mid-exposure is just
# inside the window can have obsdate just BEFORE it - query a little earlier, then filter exactly.
QUERY_LEAD = 120 * u.s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--ra", type=float, required=True)
    parser.add_argument("--dec", type=float, required=True)
    parser.add_argument("--radius-arcsec", type=float, required=True)
    parser.add_argument("--start", required=True, help="UTC, e.g. 2021-01-04T00:00")
    parser.add_argument("--end", required=True, help="UTC, exclusive, e.g. 2021-01-18T00:00")
    parser.add_argument("--within", nargs=2, metavar=("START", "END"),
                        help="optional narrower UTC query window for THIS cone; must lie inside "
                             "the campaign window (e.g. one night of a fast mover's path)")
    args = parser.parse_args()

    window = TimeWindow.from_iso(args.start, args.end)
    query = window
    if args.within:
        query = TimeWindow.from_iso(*args.within)
        if query.start < window.start or query.end > window.end:
            parser.error(f"--within [{query.start_iso}, {query.end_iso}) is not inside the campaign "
                         f"window [{window.start_iso}, {window.end_iso})")
    config = config_module.load_config()

    try:
        known_objects = alerce_client.cone_search(args.ra, args.dec, args.radius_arcsec)
        print(f"[alerce] {len(known_objects)} known object(s) near this patch (discovery only)")
    except Exception as exc:
        print(f"[alerce] cone search failed (non-blocking): {exc}")

    frames = irsa_client.search_science_frames(
        args.ra, args.dec, (query.start - QUERY_LEAD).iso, query.end.iso)
    in_window = [f for f in frames if query.contains(metadata_epoch(f["obsjd"], f["exptime"]))]
    print(f"[irsa] {len(frames)} frame(s) returned, {len(in_window)} with mid-exposure inside "
          f"[{query.start_iso}, {query.end_iso})")

    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    campaign = campaigns.ensure_campaign(
        conn, args.campaign, window,
        cone={"ra": args.ra, "dec": args.dec, "radius_arcsec": args.radius_arcsec})

    inserted, rejected = 0, 0
    for frame in in_window:
        # ZTF's own quality flags from the search metadata (amendment A3.3): a frame ZTF marks
        # unusable is recorded as rejected and never downloaded. Missing metadata is not a
        # rejection - the header check at processing time is authoritative.
        problems = []
        if frame.get("infobits") not in (None, ""):
            problems = quality_problems(
                int(frame["infobits"]), float(frame.get("seeing") or 0.0),
                float(frame["maglimit"]) if frame.get("maglimit") else None,
                config.get("quality", {}).get("max_seeing_arcsec"),
                config.get("quality", {}).get("min_maglim"),
                bool(config.get("quality", {}).get("allow_bit25_for_astrometry", False)),
                bool(config.get("quality", {}).get("allow_bit26_for_astrometry", False)))
        url = irsa_client.frame_download_url(frame)
        obsmjd = float(frame["obsjd"]) - 2400000.5
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO jobs
                (patch_id, ra, dec, night, filtercode, field, ccdid, qid, filefracday,
                 irsa_frame_url, obsmjd, campaign_id, status, error, archive_infobits)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                args.campaign,
                args.ra,
                args.dec,
                frame["obsdate"][:10],
                frame["filtercode"],
                int(frame["field"]),
                int(frame["ccdid"]),
                int(frame["qid"]),
                frame["filefracday"],
                url,
                obsmjd,
                campaign["id"],
                "rejected_quality" if problems else "pending",
                "; ".join(problems) or None,
                int(frame["infobits"]) if frame.get("infobits") not in (None, "") else None,
            ),
        )
        inserted += cur.rowcount
        rejected += cur.rowcount if problems else 0
    conn.commit()

    skipped = len(in_window) - inserted
    print(f"[jobs] inserted {inserted} new row(s) ({rejected} rejected on ZTF quality flags, "
          f"not to be downloaded), skipped {skipped} already-present")


if __name__ == "__main__":
    main()
