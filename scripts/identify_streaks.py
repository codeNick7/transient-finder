#!/usr/bin/env python
"""Identify a campaign's detected streaks with catalogued satellites (amendment S5), using
Space-Track HISTORICAL element sets: one gp_history download per campaign window
[start - max_tle_age_days, end], cached permanently (Space-Track: gp_history is "1 / lifetime";
a second download of the same window is refused). Credentials: env vars or the local untracked
.env.local (keys SPACETRACKUSER / SPACETRACKPASS) - never printed.

    .venv/bin/python scripts/identify_streaks.py --campaign phaethon-2021-01
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astropy.time import Time
from skyfield.api import load

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.config import REPO_ROOT
from transient_finder.crossref import spacetrack_client as S
from transient_finder.streaks import identify


def history_cache(config, campaign) -> tuple[Path, str, str]:
    window = db.campaign_window(campaign)
    start = Time(window.start.mjd - config["satellites"]["max_tle_age_days"], format="mjd").iso[:10]
    end = Time(window.end.mjd, format="mjd").iso[:10]
    root = Path(config["storage"]["raw_data_root"]) / "tle_history"
    return root / f"gp_history_{start}_{end}.3le", start, end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    args = parser.parse_args()
    config = config_module.load_config()
    cfg = config["satellites"]
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)
    campaign = db.get_campaign(conn, args.campaign)
    if campaign is None:
        sys.exit(f"no campaign {args.campaign!r}")
    streaks = conn.execute("SELECT s.* FROM streaks s JOIN jobs j ON j.id = s.job_id WHERE j.campaign_id = ?",
                           (campaign["id"],)).fetchall()
    if not streaks:
        print(f"[identify_streaks] {args.campaign}: no streaks - nothing to identify, no download made")
        return
    cache, start, end = history_cache(config, campaign)
    if not S.complete_marker(cache).exists():
        client = S.SpaceTrackClient(*S.read_credentials(REPO_ROOT / ".env.local"))
        try:
            info = S.complete_history(client, start, end, cache)
        finally:
            client.logout()
        print(f"[identify_streaks] element-set history {start}..{end} complete -> {cache} "
              f"({cache.stat().st_size / 1e6:.1f} MB, {info})")
    records = identify.parse_3le(cache.read_text())
    print(f"[identify_streaks] {len(records)} element sets in {cache.name}")
    ts = load.timescale()
    for s in streaks:
        sats = identify.valid_sets(records, (s["shutter_open_mjd"] + s["shutter_close_mjd"]) / 2, cfg["max_tle_age_days"], ts)
        r = identify.identify(dict(s), sats, cfg, ts)
        conn.execute("UPDATE streaks SET ident_status = ?, identified_norad = ?, identified_name = ?, ident_offset_arcsec = ?, "
                     "ident_angle_diff_deg = ?, ident_detail = ?, pred_ra0 = ?, pred_dec0 = ?, pred_ra1 = ?, pred_dec1 = ?, "
                     "pred_track_json = ? WHERE id = ?",
                     (r["ident_status"], r.get("identified_norad"), r.get("identified_name"),
                      None if r.get("ident_offset_arcmin") is None else r["ident_offset_arcmin"] * 60.0,
                      r.get("ident_angle_diff_deg"), r.get("ident_detail"), r.get("pred_ra0"), r.get("pred_dec0"),
                      r.get("pred_ra1"), r.get("pred_dec1"),
                      None if r.get("pred_track") is None else json.dumps(r["pred_track"]), s["id"]))
        conn.commit()
        print(f"[identify_streaks] streak {s['id']} (job {s['job_id']}): {r['ident_status']} "
              f"{r.get('identified_name') or ''} {r.get('ident_detail')}")


if __name__ == "__main__":
    main()
