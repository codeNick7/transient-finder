#!/usr/bin/env python
"""Run the classical detection pipeline for every 'downloaded' job in one patch+band:
input gate (valid FITS, required keys, ZTF quality flags) -> timeline gate (frame mid-exposure
inside the campaign window) -> template = IRSA reference image built entirely BEFORE the window,
reprojected onto the frame -> HOTPANTS difference image -> SExtractor -> candidates table.

Already-'detected' jobs are only re-run with --reprocess (refused when labels, cross-references
or tracklets depend on them unless --force). See docs/plan/amendment_2026-10-30.md A1/A3/A4.

Example:
    .venv/bin/python scripts/process_band.py --patch-id test-patch-1 --filtercode zr
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astropy.io import fits

from transient_finder import config as config_module
from transient_finder import db
from transient_finder.detection import hotpants, reference_images, reference_template, sextractor
from transient_finder.quality import (InvalidFrame, effective_infobits, header_quality_problems,
                                      photometry_unreliable, validate_science_file)
from transient_finder.timeline import TimelineViolation, frame_epoch, require_in_window


def header_value(header: fits.Header) -> dict:
    """All keys are REQUIRED (amendment A3.2): a missing MAGZP used to fall back silently to 0.0,
    shifting every magnitude by ~-26 (review B2); a missing key now fails the job by name."""
    return {
        "gain": float(header["GAIN"]),
        "readnoise": float(header["READNOI"]),
        "saturate": float(header["SATURATE"]),
        "mag_zeropoint": float(header["MAGZP"]),
        "seeing_fwhm": float(header["SEEING"]),
    }


# Columns that describe a sky position at an epoch (not the cutout), so they survive a
# reprocessing when re-attached to the new detection at the same position (amendment A1.2).
# rb_score is deliberately NOT here: a new difference image means a new cutout to classify.
REATTACH_COLUMNS = (
    "label", "labeled_at",
    "skybot_match", "skybot_sep_arcsec", "gaia_source_id", "gaia_sep_arcsec",
    "tle_match", "tle_sep_arcmin", "tle_epoch_mjd", "tle_check_status",
    "match_status", "crossref_epoch_mjd", "crossref_checked_at",
)
REATTACH_MAX_PIXELS = 1.5


def downstream_references(conn, job_id: int) -> dict:
    """What already depends on this job's candidates - reprocessing would destroy it."""
    q = lambda sql: conn.execute(sql, (job_id,)).fetchone()[0]
    return {
        "labels": q("SELECT COUNT(*) FROM candidates WHERE job_id = ? AND label IS NOT NULL"),
        "crossref": q("SELECT COUNT(*) FROM candidates WHERE job_id = ? AND crossref_checked_at IS NOT NULL"),
        "tracklets": q("SELECT COUNT(DISTINCT m.tracklet_id) FROM tracklet_members m "
                       "JOIN candidates c ON c.id = m.candidate_id WHERE c.job_id = ?"),
    }


def snapshot_reattachable(conn, job_id: int) -> list[dict]:
    cols = ", ".join(REATTACH_COLUMNS)
    return [dict(r) for r in conn.execute(
        f"SELECT id, x_image, y_image, {cols} FROM candidates WHERE job_id = ? "
        "AND (label IS NOT NULL OR crossref_checked_at IS NOT NULL)", (job_id,))]


def reattach(conn, job_id: int, snapshot: list[dict]) -> tuple[int, list[int]]:
    """Give each snapshotted row's values to the NEW candidate of the same job nearest its old
    pixel position, within REATTACH_MAX_PIXELS; each new candidate receives at most one (closest
    first). Returns (re-attached count, old ids that found no new detection close enough)."""
    new = [(r["id"], r["x_image"], r["y_image"]) for r in
           conn.execute("SELECT id, x_image, y_image FROM candidates WHERE job_id = ?", (job_id,))]
    pairs = []
    for old in snapshot:
        for nid, x, y in new:
            d = ((x - old["x_image"]) ** 2 + (y - old["y_image"]) ** 2) ** 0.5
            if d <= REATTACH_MAX_PIXELS:
                pairs.append((d, old["id"], nid))
    pairs.sort()
    used_old, used_new = set(), set()
    by_id = {o["id"]: o for o in snapshot}
    for _, oid, nid in pairs:
        if oid in used_old or nid in used_new:
            continue
        used_old.add(oid)
        used_new.add(nid)
        sets = ", ".join(f"{c} = ?" for c in REATTACH_COLUMNS)
        conn.execute(f"UPDATE candidates SET {sets} WHERE id = ?",
                     [by_id[oid][c] for c in REATTACH_COLUMNS] + [nid])
    return len(used_old), sorted(set(by_id) - used_old)


def retire_job(conn, row, status: str, problems: list[str], *, force: bool) -> None:
    """Take an already-detected frame that now fails the input gate out of use: its candidates
    are removed. Same dependency rule as reprocessing (amendment A1.2): refused if labels,
    cross-references or tracklets depend on it, unless --force (then dependent tracklets are
    dropped and lost labels are reported - nothing can be re-attached to a retired frame)."""
    deps = downstream_references(conn, row["id"])
    if any(deps.values()) and not force:
        print(f"[process_band] job {row['id']}: fails the input gate ({'; '.join(problems)}) but "
              f"REFUSED retiring — would destroy {deps}; use --force")
        return
    lost_labels = [r[0] for r in conn.execute(
        "SELECT id FROM candidates WHERE job_id = ? AND label IS NOT NULL", (row["id"],))]
    tracklets = [r[0] for r in conn.execute(
        "SELECT DISTINCT m.tracklet_id FROM tracklet_members m JOIN candidates c "
        "ON c.id = m.candidate_id WHERE c.job_id = ?", (row["id"],))]
    db.delete_tracklets(conn, tracklets)
    conn.execute("DELETE FROM candidates WHERE job_id = ?", (row["id"],))
    conn.execute("UPDATE jobs SET status = ?, error = ?, updated_at = datetime('now') WHERE id = ?",
                 (status, "; ".join(problems), row["id"]))
    conn.commit()
    print(f"[process_band] job {row['id']}: RETIRED as {status} ({'; '.join(problems)}); dropped "
          f"tracklets {tracklets}; labels lost {lost_labels}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-id", required=True)
    parser.add_argument("--filtercode", required=True)
    parser.add_argument("--reprocess", action="store_true",
                        help="also re-run already-'detected' jobs (default: only 'downloaded'). "
                             "Refused per job if labels, cross-reference results or tracklets "
                             "depend on its candidates, unless --force.")
    parser.add_argument("--force", action="store_true",
                        help="with --reprocess: re-attach labels and cross-reference results to "
                             "the new detection at the same position (<= 1.5 px), and DELETE "
                             "dependent tracklets + scores (they must be re-linked)")
    parser.add_argument("--template", choices=("reference", "leave-one-out"), default="reference",
                        help="reference (default): IRSA reference image built before the campaign "
                             "window (amendment A4 / D7). leave-one-out: median of the band's other "
                             "in-window frames - erases stationary transients and violates D7; kept "
                             "for comparison only")
    args = parser.parse_args()
    if args.force and not args.reprocess:
        parser.error("--force only makes sense with --reprocess")

    config = config_module.load_config()
    raw_data_root = config["storage"]["raw_data_root"]
    diff_dir = raw_data_root / args.patch_id / "diffs"
    detection_cfg = config.get("detection", {})

    conn = db.get_connection(config["database"]["path"])
    db.init_schema(conn)

    # Reference pool = every usable frame of this band, independent of which jobs get processed
    # this run (otherwise a new night's template would ignore the already-detected frames).
    pool = conn.execute(
        "SELECT * FROM jobs WHERE patch_id = ? AND filtercode = ? "
        "AND status IN ('downloaded', 'detected')",
        (args.patch_id, args.filtercode),
    ).fetchall()
    # Every frame is checked ONCE up front (amendment A3): a valid 2-D FITS file with every
    # required key, passing ZTF's own quality flags. Only passing frames may be processed or
    # serve as references - one bad file must not poison the whole band (review B1).
    usable = []
    for r in pool:
        try:
            problems = header_quality_problems(
                validate_science_file(Path(r["raw_fits_path"])), config.get("quality", {}),
                r["archive_infobits"])
            bad_status = "rejected_quality"
        except InvalidFrame as exc:
            problems, bad_status = [str(exc)], "error"
        if not problems:
            usable.append(r)
        elif r["status"] == "downloaded":
            conn.execute("UPDATE jobs SET status = ?, error = ?, updated_at = datetime('now') "
                         "WHERE id = ?", (bad_status, "; ".join(problems), r["id"]))
            conn.commit()
            print(f"[process_band] job {r['id']}: {bad_status.upper()} — {'; '.join(problems)}")
        elif not args.reprocess:
            print(f"[process_band] job {r['id']}: already detected but now FAILS the input gate "
                  f"({'; '.join(problems)}) — excluded as a reference; re-run with --reprocess to retire it")
        else:
            retire_job(conn, r, bad_status, problems, force=args.force)
    pool = usable
    to_process = [r for r in pool if r["status"] == "downloaded" or args.reprocess]
    print(f"[process_band] {len(to_process)} job(s) to process, {len(pool)} frame(s) in the "
          f"reference pool for {args.patch_id}/{args.filtercode}"
          f"{' (reprocess)' if args.reprocess else ''}")

    processed, failed, refused = 0, 0, 0
    for row in to_process:
        others = [r for r in pool if r["id"] != row["id"]]
        if args.template == "leave-one-out" and not others:
            print(f"[process_band] job {row['id']}: no other same-band frames to build a "
                  f"leave-one-out template from, skipping")
            continue

        snapshot, dropped_tracklets = [], []
        if row["status"] == "detected":
            deps = downstream_references(conn, row["id"])
            if any(deps.values()) and not args.force:
                print(f"[process_band] job {row['id']}: REFUSED reprocess — would destroy {deps}; "
                      f"use --force to re-attach labels/cross-refs and drop dependent tracklets")
                refused += 1
                continue

        try:
            science_path = Path(row["raw_fits_path"])
            science_header = fits.getheader(science_path)

            # Timeline gate (amendment section T): the frame's real mid-exposure epoch, from its
            # own header, must lie inside its campaign's window - checked before any work.
            epoch, epoch_source = frame_epoch(science_header)
            campaign = conn.execute(
                "SELECT * FROM campaigns WHERE id = ?", (row["campaign_id"],)).fetchone()
            if campaign is None:
                raise TimelineViolation(f"job {row['id']} belongs to no campaign")
            window = db.campaign_window(campaign)
            require_in_window(epoch, window, f"job {row['id']} frame")

            science_vals = header_value(science_header)

            if args.template == "reference":
                # IRSA reference built ENTIRELY before the window (D7), aligned onto this frame's
                # own WCS grid; HOTPANTS gets the derived co-add noise model (amendment A4).
                reference_id, ref_path, ref_header = reference_images.ensure_reference(
                    conn, row, raw_data_root, window)
                ref_paths = [ref_path]
                template_vals = reference_images.template_noise(
                    ref_header, science_vals["gain"], science_vals["readnoise"])
            else:
                reference_id = None
                ref_paths = [Path(r["raw_fits_path"]) for r in others]
                # leave-one-out simplification (Phase 2): first other frame's own header values
                template_vals = header_value(fits.getheader(ref_paths[0]))
            template_data = hotpants.mask_invalid_template_pixels(
                reference_template.build_reference_template(ref_paths, science_header))

            template_path = diff_dir / f"ref_for_job_{row['id']}.fits"
            template_path.parent.mkdir(parents=True, exist_ok=True)
            fits.writeto(template_path, template_data, header=science_header, overwrite=True)

            diff_path = diff_dir / f"diff_job_{row['id']}.fits"
            hotpants.run_hotpants(
                science_path, template_path, diff_path,
                science_gain=science_vals["gain"],
                science_readnoise=science_vals["readnoise"],
                science_saturate=science_vals["saturate"],
                template_gain=template_vals["gain"],
                template_readnoise=template_vals["readnoise"],
                template_saturate=template_vals["saturate"],
                timeout_s=detection_cfg.get("hotpants_timeout_s", hotpants.DEFAULT_TIMEOUT_S),
            )

            # HOTPANTS can "succeed" with garbage output (amendment A4) - verify before detecting
            hotpants.check_difference_image(fits.getdata(diff_path), fits.getdata(science_path),
                                            max_abs=science_vals["saturate"] + template_vals["saturate"])

            catalog_path = diff_dir / f"catalog_job_{row['id']}.cat"
            table = sextractor.run_sextractor(
                diff_path, catalog_path,
                gain=science_vals["gain"],
                saturate=science_vals["saturate"],
                mag_zeropoint=science_vals["mag_zeropoint"],
                seeing_fwhm=science_vals["seeing_fwhm"],
                timeout_s=detection_cfg.get("sextractor_timeout_s", 300.0),
            )

            # Replace this job's candidates in ONE transaction. Anything that depends on the old
            # rows was either refused above or (--force) is snapshotted / dropped here; with
            # foreign keys on, a missed dependency makes the DELETE fail instead of orphaning.
            if row["status"] == "detected":
                snapshot = snapshot_reattachable(conn, row["id"])
                dropped_tracklets = [r[0] for r in conn.execute(
                    "SELECT DISTINCT m.tracklet_id FROM tracklet_members m "
                    "JOIN candidates c ON c.id = m.candidate_id WHERE c.job_id = ?", (row["id"],))]
                db.delete_tracklets(conn, dropped_tracklets)
            conn.execute("DELETE FROM candidates WHERE job_id = ?", (row["id"],))
            for source in table:
                conn.execute(
                    """
                    INSERT INTO candidates
                        (job_id, patch_id, night, filtercode, x_image, y_image, ra, dec,
                         flux_auto, fluxerr_auto, mag_auto, magerr_auto, fwhm_image, flags,
                         class_star, diff_image_path, obsmjd, science_image_path,
                         template_image_path, epoch_mid_mjd, reference_image_id, photometry_unreliable,
                         a_image, b_image, theta_image)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row["id"], args.patch_id, row["night"], args.filtercode,
                        float(source["X_IMAGE"]), float(source["Y_IMAGE"]),
                        float(source["ALPHA_J2000"]), float(source["DELTA_J2000"]),
                        float(source["FLUX_AUTO"]), float(source["FLUXERR_AUTO"]),
                        float(source["MAG_AUTO"]), float(source["MAGERR_AUTO"]),
                        float(source["FWHM_IMAGE"]), int(source["FLAGS"]),
                        float(source["CLASS_STAR"]), str(diff_path), row["obsmjd"],
                        str(science_path), str(template_path), epoch.mjd, reference_id,
                        int(photometry_unreliable(effective_infobits(science_header, row["archive_infobits"]))),
                        float(source["A_IMAGE"]), float(source["B_IMAGE"]), float(source["THETA_IMAGE"]),
                    ),
                )
            reattached, lost = reattach(conn, row["id"], snapshot) if snapshot else (0, [])
            conn.execute(
                "UPDATE jobs SET status = 'detected', epoch_mid_mjd = ?, epoch_source = ?, "
                "reference_image_id = ?, photometry_unreliable = ?, error = NULL, "
                # new difference image: its streaks and trails must be measured again
                "streaks_checked_at = NULL, trails_measured_at = NULL, "
                "updated_at = datetime('now') WHERE id = ?",
                (epoch.mjd, epoch_source, reference_id,
                 int(photometry_unreliable(effective_infobits(science_header, row["archive_infobits"]))), row["id"]),
            )
            conn.commit()
            print(f"[process_band] job {row['id']}: {len(table)} candidate(s)"
                  + (f"; re-attached {reattached}/{len(snapshot)} label/cross-ref row(s), "
                     f"lost {lost}; dropped tracklets needing re-link: {dropped_tracklets}"
                     if row["status"] == "detected" else ""))
            processed += 1
        except reference_images.ReferenceDownloadError as exc:
            conn.rollback()
            # transient: keep the job's status so the next run retries it; record why it waited
            conn.execute("UPDATE jobs SET error = ?, updated_at = datetime('now') WHERE id = ?", (str(exc), row["id"]))
            conn.commit()
            print(f"[process_band] job {row['id']}: reference download failed, will retry — {exc}")
            failed += 1
        except reference_images.NoValidReference as exc:
            conn.rollback()  # never commit a half-finished replacement
            if row["status"] == "detected":
                # its existing candidates came from a template that can't be validated under D7
                retire_job(conn, row, "no_valid_reference", [str(exc)], force=args.force)
            else:
                conn.execute("UPDATE jobs SET status = 'no_valid_reference', error = ?, "
                             "updated_at = datetime('now') WHERE id = ?", (str(exc), row["id"]))
                conn.commit()
                print(f"[process_band] job {row['id']}: NO VALID REFERENCE — {exc}")
            failed += 1
        except TimelineViolation as exc:
            conn.rollback()  # never commit a half-finished replacement
            conn.execute(
                "UPDATE jobs SET status = 'outside_window', error = ?, "
                "updated_at = datetime('now') WHERE id = ?",
                (str(exc), row["id"]),
            )
            conn.commit()
            print(f"[process_band] job {row['id']}: REFUSED (timeline) — {exc}")
            failed += 1
        except Exception as exc:
            conn.rollback()  # never commit a half-finished replacement
            # A failed RE-process leaves the old, valid candidates in place (rolled back), so the
            # job stays 'detected' with the error recorded; a first-time failure is 'error'.
            conn.execute(
                "UPDATE jobs SET status = ?, error = ?, updated_at = datetime('now') WHERE id = ?",
                ("detected" if row["status"] == "detected" else "error", str(exc), row["id"]),
            )
            conn.commit()
            print(f"[process_band] job {row['id']}: FAILED — {exc}")
            failed += 1

    print(f"[process_band] {processed} processed, {failed} failed, {refused} refused (dependencies)")


if __name__ == "__main__":
    main()
