#!/usr/bin/env python
"""Cross-reference candidates against known catalogs: SkyBoT (asteroids/comets), Gaia DR3
(stars), CelesTrak TLEs (satellites, via skyfield).

Example:
    .venv/bin/python scripts/cross_reference.py --patch-id yr4-2024-validation \\
        --filtercode zi --catalogs skybot,gaia --limit 30
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.crossref import gaia_client, skybot_client, tle_client


def _process(rows, conn, xref, catalogs, config) -> dict:
    satellites = None
    if "tle" in catalogs:
        satellites = tle_client.get_active_satellites(
            Path(config["celestrak"]["tle_cache_path"]), config["celestrak"]["min_refresh_hours"]
        )
        print(f"[cross_reference] loaded {len(satellites)} active satellites")

    counts = {}
    max_tle_age = config["satellites"]["max_tle_age_days"]
    for row in rows:
        # A7.3 (review B4): one candidate whose catalog call fails must not block the rest - its
        # failure is recorded (match_status 'error' + reason, crossref_checked_at left NULL so a
        # later run retries it) and the batch continues.
        try:
            _process_one(row, conn, xref, catalogs, satellites, max_tle_age, counts)
        except Exception as exc:  # network/catalog failure of THIS candidate only
            conn.execute("UPDATE candidates SET match_status = 'error', match_detail = ? WHERE id = ?",
                         (f"{type(exc).__name__}: {exc}"[:500], row["id"]))
            conn.commit()
            counts["error"] = counts.get("error", 0) + 1
            print(f"[cross_reference] candidate {row['id']}: ERROR - {type(exc).__name__}: {exc}")

    print(f"[cross_reference] done: {counts}")
    return counts


def _process_one(row, conn, xref, catalogs, satellites, max_tle_age, counts) -> None:
    # Preserve existing results from catalogs not re-checked this run — a partial-catalog
    # invocation (e.g. --catalogs tle on a candidate already skybot/gaia-checked) must not
    # wipe prior columns to NULL. Confirmed as a real bug: running --catalogs tle alone
    # cleared a previously-recorded skybot_match back to NULL before this fix.
    skybot_match, skybot_sep = row["skybot_match"], row["skybot_sep_arcsec"]
    gaia_source_id, gaia_sep = row["gaia_source_id"], row["gaia_sep_arcsec"]
    tle_match, tle_sep = row["tle_match"], row["tle_sep_arcmin"]
    tle_epoch, tle_status = row["tle_epoch_mjd"], row["tle_check_status"]
    xref_epoch = row["crossref_epoch_mjd"]

    # Every catalog is evaluated at the candidate's own MID-EXPOSURE epoch (amendment T3);
    # without it nothing time-dependent can be checked honestly, so nothing is.
    epoch = row["epoch_mid_mjd"]
    if epoch is not None:
        if "skybot" in catalogs:
            matches = skybot_client.cone_search(
                row["ra"], row["dec"], epoch, xref["skybot_search_radius_arcsec"],
                xref["obscode"],
            )
            skybot_match, skybot_sep = ((matches[0]["name"], matches[0]["separation_arcsec"])
                                        if matches else (None, None))

        if "gaia" in catalogs:
            matches = gaia_client.cone_search(
                row["ra"], row["dec"], xref["gaia_radius_arcsec"], epoch,
                xref["gaia_max_proper_motion_arcsec_per_yr"],
            )
            gaia_source_id, gaia_sep = ((matches[0]["source_id"], matches[0]["separation_arcsec"])
                                        if matches else (None, None))

        if "tle" in catalogs:
            if not tle_client.valid_element_sets(satellites, epoch, max_tle_age):
                # no orbit data valid at this epoch: "not applicable", never "no satellite"
                tle_match, tle_sep, tle_epoch, tle_status = None, None, None, "not_applicable"
            else:
                matches = tle_client.match_satellites(
                    row["ra"], row["dec"], epoch, satellites, xref["tle_radius_arcmin"],
                    xref["observer"]["lat_deg"], xref["observer"]["lon_deg"],
                    xref["observer"]["elevation_m"], max_tle_age_days=max_tle_age,
                )
                tle_status = "checked"
                tle_match, tle_sep, tle_epoch = (
                    (matches[0]["name"], matches[0]["separation_arcmin"],
                     matches[0]["element_set_epoch_mjd"]) if matches else (None, None, None))
        xref_epoch = epoch

    if epoch is None:
        # nothing time-dependent could be checked: say so, never "unmatched"
        match_status = "not_checked_no_epoch"
    elif skybot_match is not None and skybot_sep <= xref["skybot_match_radius_arcsec"]:
        match_status = "known_asteroid"
    elif skybot_match is not None:
        match_status = "known_asteroid_distant"
    elif tle_match is not None:
        match_status = "known_satellite"
    elif gaia_source_id is not None:
        match_status = "known_star"
    else:
        match_status = "unmatched"
    counts[match_status] = counts.get(match_status, 0) + 1

    conn.execute(
        """
        UPDATE candidates SET
            skybot_match = ?, skybot_sep_arcsec = ?,
            gaia_source_id = ?, gaia_sep_arcsec = ?,
            tle_match = ?, tle_sep_arcmin = ?, tle_epoch_mjd = ?, tle_check_status = ?,
            match_status = ?, crossref_epoch_mjd = ?, crossref_checked_at = datetime('now')
        WHERE id = ?
        """,
        (skybot_match, skybot_sep, gaia_source_id, gaia_sep, tle_match, tle_sep, tle_epoch,
         tle_status, match_status, xref_epoch, row["id"]),
    )
    conn.commit()
    print(f"[cross_reference] candidate {row['id']}: {match_status} "
          f"(skybot={skybot_match}@{skybot_sep}, gaia_sep={gaia_sep}, tle={tle_match}, "
          f"tle_check={tle_status}, epoch={epoch})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-id")
    parser.add_argument("--filtercode")
    parser.add_argument("--catalogs", required=True, help="comma list: skybot,gaia,tle")
    parser.add_argument("--limit", type=int, default=None,
                         help="cap candidates processed — real measured latency (docs/plan "
                              "Phase 6) is ~2.7s/candidate for SkyBoT and ~21s/candidate for "
                              "Gaia's synchronous cone search, so an unbounded run over "
                              "thousands of real candidates is impractical without batching/"
                              "parallelization (flagged as a Phase 8 scale concern, not solved "
                              "here)")
    parser.add_argument("--candidate-ids", default=None,
                         help="comma list of specific candidates.id to check, bypassing "
                              "patch/band/limit selection — for targeted real validation")
    args = parser.parse_args()
    catalogs = set(args.catalogs.split(","))

    config = config_module.load_config()
    xref = config["cross_reference"]
    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)

    if args.candidate_ids:
        ids = [int(i) for i in args.candidate_ids.split(",")]
        placeholders = ",".join("?" * len(ids))
        rows = conn.execute(
            f"SELECT * FROM candidates WHERE id IN ({placeholders})", ids
        ).fetchall()
        print(f"[cross_reference] {len(rows)} specifically-targeted candidate(s), "
              f"catalogs={catalogs}")
        _process(rows, conn, xref, catalogs, config)
        return

    query = (
        "SELECT * FROM candidates WHERE patch_id = ? AND filtercode = ? "
        "AND crossref_checked_at IS NULL"
    )
    params = [args.patch_id, args.filtercode]
    if args.limit:
        query += " LIMIT ?"
        params.append(args.limit)
    rows = conn.execute(query, params).fetchall()
    print(f"[cross_reference] {len(rows)} unchecked candidate(s), catalogs={catalogs}")
    _process(rows, conn, xref, catalogs, config)


if __name__ == "__main__":
    main()
