#!/usr/bin/env python
"""One-time, idempotent migration of data collected BEFORE the timeline core (amendment T-j):
attach a patch's existing jobs to a campaign with an explicit UTC window, backfill each frame's
mid-exposure epoch from its real FITS header onto the job and its candidates, and clear
satellite matches that came from element sets not valid at the candidate's epoch.

Refuses (and changes nothing for that job) if a frame's real epoch is outside the window.
Back up the DB first (data/backups/). Run once per pre-existing patch, e.g. with the windows
the original seed_jobs.py calls actually used (IRSA treats bare dates as 00:00 UTC):
    .venv/bin/python scripts/migrate_timeline.py --campaign test-patch-1 \\
        --start 2026-08-21T00:00 --end 2026-08-24T00:00 --ra 30.0 --dec 10.0 --radius-arcsec 300
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astropy.io import fits

from transient_finder import campaigns
from transient_finder import config as config_module
from transient_finder import db
from transient_finder.timeline import TimeWindow, frame_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, help="also the existing jobs.patch_id")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--ra", type=float, required=True)
    parser.add_argument("--dec", type=float, required=True)
    parser.add_argument("--radius-arcsec", type=float, required=True)
    args = parser.parse_args()

    window = TimeWindow.from_iso(args.start, args.end)
    config = config_module.load_config()
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    campaign = campaigns.ensure_campaign(
        conn, args.campaign, window,
        cone={"ra": args.ra, "dec": args.dec, "radius_arcsec": args.radius_arcsec})

    jobs = conn.execute("SELECT * FROM jobs WHERE patch_id = ?", (args.campaign,)).fetchall()
    attached, refused = 0, 0
    for job in jobs:
        if job["raw_fits_path"] is None:
            conn.execute("UPDATE jobs SET campaign_id = ? WHERE id = ?", (campaign["id"], job["id"]))
            attached += 1
            continue
        epoch, source = frame_epoch(fits.getheader(job["raw_fits_path"]))
        if not window.contains(epoch):
            print(f"[migrate_timeline] job {job['id']}: frame mid-exposure {epoch.isot} is OUTSIDE "
                  f"[{window.start_iso}, {window.end_iso}) - left unattached")
            refused += 1
            continue
        conn.execute("UPDATE jobs SET campaign_id = ?, epoch_mid_mjd = ?, epoch_source = ? WHERE id = ?",
                     (campaign["id"], epoch.mjd, source, job["id"]))
        conn.execute("UPDATE candidates SET epoch_mid_mjd = ? WHERE job_id = ?", (epoch.mjd, job["id"]))
        attached += 1

    # Satellite matches made before element-set epochs were recorded (review F3) cannot be shown
    # to be time-valid - clear them, and re-derive match_status only where it came from them.
    max_age = config["satellites"]["max_tle_age_days"]
    stale = conn.execute(
        """SELECT c.id, c.match_status, c.skybot_match, c.skybot_sep_arcsec, c.gaia_source_id
           FROM candidates c JOIN jobs j ON j.id = c.job_id
           WHERE j.campaign_id = ? AND c.tle_match IS NOT NULL
             AND (c.tle_epoch_mjd IS NULL OR c.epoch_mid_mjd IS NULL
                  OR abs(c.tle_epoch_mjd - c.epoch_mid_mjd) > ?)""",
        (campaign["id"], max_age)).fetchall()
    xref = config["cross_reference"]
    for c in stale:
        status = c["match_status"]
        if status == "known_satellite":
            if c["skybot_match"] is not None:
                status = ("known_asteroid" if c["skybot_sep_arcsec"] <= xref["skybot_match_radius_arcsec"]
                          else "known_asteroid_distant")
            else:
                status = "known_star" if c["gaia_source_id"] is not None else "unmatched"
        conn.execute(
            """UPDATE candidates SET tle_match = NULL, tle_sep_arcmin = NULL, tle_epoch_mjd = NULL,
                   tle_check_status = 'invalidated_stale_elements', match_status = ? WHERE id = ?""",
            (status, c["id"]))
    conn.commit()
    print(f"[migrate_timeline] campaign {args.campaign!r}: {attached} job(s) attached, {refused} "
          f"refused (outside window), {len(stale)} stale satellite match(es) cleared")


if __name__ == "__main__":
    main()
