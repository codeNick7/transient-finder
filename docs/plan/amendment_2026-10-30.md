# Implementation Plan — Amendment 1 (2026-10-30, revision 2)

Fixes every finding in `docs/plan/review_2026-10-30.md` and realigns the project with its goal,
restated by the user on 2026-10-30:

> Detect transients from sky-survey data, eliminate false positives using image-processing
> techniques/algorithms that already exist, and use AI detection on top of that. Satellites get
> their own section: detect their streaks and identify them by labelling. In non-satellite views,
> remove the streaks, but keep them in the satellite section's images. Candidate images must show
> the object's movement over time. A run is defined by a time window D1:T1 → D2:T2, and **all
> data from every source (science, reference, ephemerides, satellite orbits, catalogs) must
> follow that same timeline.**

**Status: APPROVED by the user (2026-10-30). DONE (2026-10-31)** except three items, each
still marked open below: A9.1 (partial: four legacy scripts still hold their logic), A10.5
(launchd, only when the user asks) and H6 (optional anomaly score, to be scoped with the user).
*Status line updated 2026-11-12 (doc reconciliation).* This file is the build order and
TODO tracker; `implementation_plan.md` keeps the history of Phases 0–8.

## Decisions (answered by the user, 2026-10-30)

| # | Decision | Answer |
|---|---|---|
| D1 | Approve plan | Yes |
| D2 | Satellite orbit data for past windows | User registers a **Space-Track.org** account (historical orbit data) |
| D3 | Satellites | **Their own section**: detect streaks, identify and label them. Mask streaks in non-satellite views, keep them in satellite views |
| D4 | Labels for fine-tuning | Automatic labels plus user review of a sample in the dashboard |
| D5 | Coverage target | ≥80% for the library; scripts kept thin; dashboard covered by `AppTest` |
| D6 | Reprocessing | Approved (after the A0 backup) |
| D7 | Reference data timeline | References must be built **entirely before D1**: enforced in code and tested |
| D8 | Main validation target | **Not 2024 YR4.** A well-known asteroid that ZTF imaged several times in one window: proposed **(3200) Phaethon, 2021-01-04 → 2021-01-17** (V12). YR4 stays as a secondary single-frame trail check |

## Ground rules

1. **Every new test must be shown to catch its bug.** Before a test counts, run it once against
   a deliberately broken version of the code (an in-memory mutation) and record that it fails.
   A test that passes on broken code is rewritten or deleted.
2. **Acceptance is measured on real data.** Where no pass threshold is known in advance, the
   first measurement becomes the baseline. It is reported as-is, and the user decides. No
   threshold gets invented after the fact to make a result pass.
3. **Nothing destructive on real data without a backup and the user's go-ahead.**
4. **No regressions.** Full default suite plus coverage after every step; live tests only at
   steps that touch external services, never in a loop.
5. New dependencies go into `requirements*.txt` first and are installed from there. Every new
   third-party algorithm or model gets its license checked before adoption.
6. **Timeline rule (D7):** no record enters the DB unless its time is valid for its campaign
   window, under the per-source rules in section T.

## Facts verified while preparing this amendment

| # | Fact | How verified |
|---|---|---|
| V1 | IRSA has deep reference images for every field/CCD/quadrant/filter in our 2 existing windows: 15–34 frames each, limiting mag 21.1–22.4 vs 19.2 for a single frame | Live IRSA `products/ref` query |
| V2 | Reference URL pattern `…/ibe/data/ztf/products/ref/{fff}/field{ffffff}/{filter}/ccd{cc}/q{q}/ztf_{ffffff}_{filter}_c{cc}_q{q}_refimg.fits` | HTTP 200, 40,970,880 bytes for 3 references |
| V3 | In our 2 existing windows, same-night revisits are always in a **different** filter, 25 min to 2 h apart. (Phaethon's window, by contrast, has same-filter sequences: V12) | Live IRSA `products/sci` query |
| V4 | Linking within one night fits the memory gate: 23,603 real candidates, 0–1°/day, any direction, 10″ bins → 0.997 GiB. The same window across nights → 299,428 GiB | `estimate_hough_bytes` on real DB rows |
| V5 | Science headers have `INFOBITS`, `SEEING`, `MAGLIM`, `MAGZP`, `MAGZPUNC`, `SHUTOPEN`, `SHUTCLSD`, `EXPTIME` | Real header, job 29 |
| V6 | digest2 ignores `band` for directly built Observations: magnitudes have to be V-corrected by us (g −0.28, r +0.23, i +0.39, from digest2's own table) | Read `digest2/observation.py` |
| V7 | SkyBoT returns `RA_rate`, `DEC_rate`, `posunc` | `astroquery.imcce.conf.field_names` |
| V8 | Cached TLE epochs: 2026-10-06 to 2026-10-31, i.e. invalid for 2024-12 and 2026-08 frames | Loaded the real cache |
| V9 | `/Volumes` is root-owned, so an unmounted drive fails loudly | `ls -ld` |
| V10 | **ZTF imaged 2024 YR4 in exactly one frame on 2024-12-27** (415/16/1 zi 10:06:38). Path projected from SkyBoT rates and searched hourly, ±30 min, 03:00–14:00 UTC. Other nights not checked | Live SkyBoT + IRSA |
| V11 | **2024 YR4 is trailed in that frame**: elongation 2.28 vs median 1.06 for 400 bright stars in the same frame (only 2.5% of them reach 2.28). Major axis at −26° vs −39° predicted from its motion; predicted trail length 9.1 px. The earlier docs blamed its shape on subtraction quality; that explanation was at least incomplete | Image moments on the real science and diff cutouts |
| V12 | **(3200) Phaethon**: 224 ZTF observations on 59 nights. On 2021-01-04/10/12/13/14/16/17 there were 4–5 zr frames per night, ~3.5 min apart, mag 15.9–16.7, motion ~1.31°/day (≈1.6″ per 30 s exposure, nearly point-like). Quadrants seen: 441/8/2 (01-04), 494/4/4 (01-13), 494/5/3 (01-17) | MPC observations API + IRSA |
| V13 | The timeline rule matters in practice: of the references covering Phaethon's positions, 1434/13/1 ends 2021-08-25 (after the window, so it must be rejected), while 441/8/2, 494/4/4 and 494/5/3 all end in 2018 (valid) | IRSA `products/ref` metadata |
| V14 | ZTF time keywords: `OBSMJD` ≈ 1 s before `SHUTOPEN`; mid-exposure = (`SHUTOPEN`+`SHUTCLSD`)/2 ≈ OBSMJD + 16 s. The MPC time for YR4 equals `SHUTOPEN` (±0.02 s). *Corrected 2026-10-31: Phaethon's MPC I41 times are mid-exposure, so the convention varies by submission* | Real header + ground-truth JSON |
| V15 | **The YR4 "4.80″ detection offset is mostly a time-convention mismatch**: the trail centroid is at mid-exposure, and the MPC time is shutter-open. Shifting by 15 s of YR4 motion reduces the offset to **1.84″** | Computed from real DB values and SkyBoT rates |
| V16 | JPL Horizons (`ssd.jpl.nasa.gov`) did not resolve from this machine (DNS failure); IRSA, MPC and SkyBoT did | Live attempt |

Still unverified (each is checked inside its step before code depends on it): reference-header
GAIN/READNOI/SATURATE/MAGZP; ZTF mask image (`mskimg`) availability at IRSA; SkyBoT maximum cone
radius; whether `RA_rate` includes cos(Dec); Gaia query size per quadrant; Space-Track API rate
limits and terms; Streamlit `AppTest` against our app; the license of each candidate streak and
cosmic-ray algorithm.

## Build order

**A0 → T → A1 → A3 → A4 → A5 → H1–H2 → A6 → S → A7 → H3–H6 → A8 → A9 → A10.**
Safety first, then the timeline core, so that every later step is built on it rather than
retrofitted.

---

### A0 — Safety net — DONE (2026-10-30)

- [x] A0.1 Backup `data/backups/transient_finder_20261030_215650.db` with a manifest (SHA-256,
      row counts 21/110,315/42/42 identical to the live DB, `integrity_check` ok).
- [x] A0.2 Labels exported to `data/backups/labels_20261030_215650.json`: 86586 rejected,
      90245 approved, with job, `filefracday`, x/y and RA/Dec keys for re-attaching by position.
- [x] A0.3 `TRANSIENT_FINDER_CONFIG` env var in `config.load_config()`, falling back to the
      default config.
- [x] A0.4 `tests/scripts/`: 31 tests run every real script's `main()` against a temporary
      config, DB and data root. External services are faked at the function or HTTP boundary;
      HOTPANTS, SExtractor, find_asteroids, digest2 and braai run for real. Known bugs are
      pinned as strict xfails that assert the correct behaviour: F4 (labels, tracklet ids), B1
      (HTML-as-FITS), B1 blast radius (new, below), B4, B5, F3. Every xfail was rerun with
      `--runxfail` to confirm it fails on its intended assertion, not by accident.
- [x] A0.5 The fake channel-order test is replaced by a channel-order test and an
      independence test. The trivial uint8 test is replaced by a monotonic + black-floor test
      (its old name "full_range" was itself false for the sigma stretch: a linear ramp's top
      maps to ~103). New tests for `cutout_local_position` (4 cases incl. edge, fractional) and
      `mark_position` (asymmetric point).
- [x] **Mutation pass**: 24 deliberate in-memory or textual mutations across the new tests.
      23 were caught on the first pass. The survivor (`INSERT OR REPLACE` in `seed_jobs`,
      which would silently reset downloaded jobs to `pending`) exposed a count-only assertion;
      the test was strengthened and now catches it. Harness kept outside the repo (scratchpad);
      `TF_SCRIPT_MUTATION` support lives in `tests/scripts/conftest.py`.
- [x] **Result**: 83 passed, 7 xfailed (known bugs), 0 failed. Coverage went from 36% to
      **82%** (scripts 0% → 92–99%; `display.py` 56% → 92%; `dashboard/app.py` still 0%, to be
      covered in A8.6). The real DB was verified unchanged afterwards.

### A0.6 — Memory incident and fix (2026-10-30, unplanned, safety-critical)

- **What happened:** the new script test for "the memory gate refuses an oversized search"
  (v≤5°/day, 0–360°, dx=0.5″) spiked the machine's memory. The user saw an iTerm memory warning;
  the process was killed and pressure recovered.
- **Root cause (read from source, not guessed):** `find_asteroids.directions.SearchDirections.b`
  builds the **full square velocity grid** of side ceil(2·v_max·dt/dx+1) before any speed or
  angle mask. `estimate_hough_bytes()` reads `.b`, so **the gate itself allocated the grid
  before it could refuse**: 144,001² = 2.07×10¹⁰ points for those parameters. Earlier real
  runs had been exposed too: the documented "refused at 42M GiB" run (1.5°/day, 2 d, 2″) would
  have built ~1.2×10⁸ points ≈ 12 GB before refusing.
- **Fix:** `estimate_direction_grid_gib()` computes the grid size arithmetically and refuses
  in `link_tracklets()` **before** `SearchDirections` is touched. Bytes per point were measured
  with tracemalloc on 3 tiny grids (99.8–99.9 B/point every time); the constant is set to 128
  for margin. The grid-side formula was checked against the library's own `np.arange` on 3
  parameter sets.
- **Tests:** `tests/unit/test_find_asteroids_direction_grid_gate.py`. All resource-gate tests
  now substitute `GuardedDirections`, whose `.b` raises immediately, so a gate regression fails
  fast instead of allocating. Mutation-checked (gate disabled → test fails safely).
- **Remaining cost to note:** the pre-existing component test
  `test_link_tracklets_refuses_oversized_search_without_calling_search` still builds a ~1.3 GB
  grid (it exercises the Hough gate, which needs `.b`). That's acceptable on this machine but
  is a candidate for trimming in A9.

### New findings from A0 (added to the build order)

- **B1 blast radius:** a single non-FITS file in a band makes **every** job in that band fail,
  because it's used as a reference for all of them (pinned as a strict xfail; fixed by A3.1 +
  A4).
- **`match_satellites` has no above-horizon check**: positions below the horizon can "match".
  Added to S5.
- **`celestrak.tle_cache_path` is never resolved to an absolute path**, so it depends on the
  directory a script runs from. Added to A9.2.

### T — Timeline core (new; D7, user requirement)

One module owns time: `transient_finder/timeline.py`. Every stage gets its times through it.

- [x] T1 **Campaign = sky region + time window.** New `campaigns` table: id, name, region (JSON
      list of cones), `start_utc`, `end_utc` (ISO, minute precision or finer, UTC, half-open
      `[start, end)`). Every job, reference, streak, cross-reference result and label row
      carries `campaign_id`. `seed_jobs.py` takes `--start 2021-01-04T00:00 --end
      2021-01-18T00:00` instead of date-only arguments.
- [x] T2 **One epoch convention: mid-exposure UTC.** `frame_epoch(header)` = midpoint of
      `SHUTOPEN`/`SHUTCLSD`; fallback `OBSMJD + EXPTIME/2`, logged. Raw `OBSMJD` stays for
      traceability. New candidate column `epoch_mid_mjd`, used by everything downstream:
      linking, digest2, SkyBoT, satellites, Gaia propagation and dashboard captions.
- [x] T3 **Per-source rules**, each enforced in code with a named error when violated:

| Source | Rule |
|---|---|
| IRSA science frames | mid-exposure ∈ `[start, end)`; the query uses full timestamps, then a post-filter on the real header |
| IRSA references | `endobsdate < start` (built entirely before D1); otherwise the frame is `no_valid_reference` (never silently using an invalid one) |
| SkyBoT / ephemerides | queried at each frame's mid-exposure epoch from site I41 |
| MPC ground truth | compared at the same epoch as the detection: truth converted from its own time tag (V14) using the object's rate |
| Satellite orbit data (Space-Track history) | element set with epoch nearest the frame's mid-exposure; \|Δ\| ≤ `satellites.max_tle_age_days` (justified in S1) or "not applicable"; the track is predicted over `[SHUTOPEN, SHUTCLSD]` |
| Gaia DR3 | J2016.0 positions propagated to the frame epoch with proper motion (astropy `apply_space_motion`); sources without proper motion flagged |
| ALeRCE (context only) | only alerts detected inside the window |
| Dashboard | every view filtered by campaign window |

- [x] T4 **Audit**: `audit_campaign(conn, campaign_id)` lists every violation of T3 already in
      the DB. It runs at the end of every pipeline run and must return zero. It runs once now
      against the existing data, and every violation found is reported to the user (the
      invalid TLE matches will be among them).
- [x] T5 **Dedicated tests** (`tests/unit/test_timeline.py`,
      `tests/component/test_timeline_sources.py`), each mutation-proven, with boundary values:
      exactly at start (in), exactly at end (out), 1 s either side; a window crossing UTC
      midnight; a reference ending exactly at start (rejected) or 1 s before (accepted); TLE
      age at the limit; Gaia propagation against a known high-proper-motion star; the
      mid-exposure fallback; and two real-data fixtures with recorded values: the Phaethon
      reference set (1434/13/1 rejected, 441/8/2 accepted, V13) and the YR4 epoch correction
      (4.80″ → 1.84″, V15).
- **Deliverable:** a written confirmation to the user listing exactly which code paths now go
  through `timeline.py`, the test names, and the mutation result for each (as requested).

#### T — implementation TODO — DONE (2026-10-30)

- [x] T-a `transient_finder/timeline.py` (100% covered).
- [x] T-b Schema, additive only: `campaigns`; `reference_images` (named so because
      `REFERENCES` is an SQL keyword; filled in A4); `jobs.campaign_id/epoch_mid_mjd/
      epoch_source`; `candidates.epoch_mid_mjd/crossref_epoch_mjd/tle_epoch_mjd/
      tle_check_status`.
- [x] T-c `seed_jobs.py --campaign --start --end`. **The command-line interface changed**: the
      old `--patch-id/--start-date/--end-date` are gone (a date-only window is now refused).
- [x] T-d `process_band.py` timeline gate → new job status `outside_window`.
- [x] T-e Linking, digest2, cross-reference and dashboard captions use `epoch_mid_mjd`.
- [x] T-f Satellites: `valid_element_sets` + required `max_tle_age_days`;
      `tle_check_status` `checked` / `not_applicable` / `invalidated_stale_elements`.
      Config `satellites.max_tle_age_days: 3` is **provisional** until S1. The F3 strict xfail
      is now a passing test.
- [x] T-g Gaia: query widened by 10.4″/yr × |epoch − J2016|; each star propagated before
      matching. Verified **live** with Barnard's star: found at its propagated 2024 position,
      correctly not found at its J2016 position (it moves ~93″ over 2016→2024).
- [x] T-h `check_ground_truth.py --truth-mjd --ra-rate --dec-rate`.
- [x] T-i `transient_finder/audit.py` + `scripts/audit_campaign.py` (exit 1 on any violation).
- [x] T-j Real DB migrated (fresh backup `transient_finder_20261030_223622_pre_timeline.db`):
      2 campaigns with the windows the original seed commands used (IRSA read bare dates as
      00:00 UTC). All 21 real frames have shutter keywords, and mid-exposure falls 15.6–16.4 s
      after OBSMJD. All 21 are inside their windows. The 1 stale satellite match (RAVAN on
      96696) was cleared. Row counts and both labels are unchanged.
- [x] T-k Tests and mutation proof (below).

#### T — confirmation report (the user asked for this explicitly)

**Code paths that now go through the timeline core:**

| Path | What it does with time |
|---|---|
| `scripts/seed_jobs.py` | `TimeWindow.from_iso` (refuses date-only or non-UTC); IRSA queried with a 120 s lead; keeps only frames whose `metadata_epoch` (obsjd + exptime/2) is inside the window; `ensure_campaign` refuses to change an existing window |
| `scripts/process_band.py` | `frame_epoch(header)` from the real SHUTOPEN/SHUTCLSD; `require_in_window` before any processing; writes `epoch_mid_mjd` to the job and every candidate |
| `scripts/link_tracklets.py` | links on `epoch_mid_mjd` |
| `transient_finder/scoring/digest2_client.py` | observations timed and sorted by `epoch_mid_mjd` |
| `scripts/cross_reference.py` | SkyBoT, Gaia and satellites all evaluated at `epoch_mid_mjd`; records `crossref_epoch_mjd`; no epoch → `not_checked_no_epoch`, never "unmatched" |
| `transient_finder/crossref/gaia_client.py` | proper-motion propagation J2016.0 → frame epoch |
| `transient_finder/crossref/tle_client.py` | only element sets within `max_tle_age_days` of the epoch; UTC handled via `ts.from_astropy` (was `ut1_jd`) |
| `scripts/check_ground_truth.py` | truth moved to each candidate's epoch with `shift_by_rate` |
| `dashboard/app.py` | captions and ordering by mid-exposure UTC |
| `transient_finder/audit.py`, `scripts/audit_campaign.py` | checks all of the above on stored data |

**Dedicated tests:** `tests/unit/test_timeline.py` (37), `tests/unit/test_audit.py` (5),
`tests/unit/test_gaia_propagation.py` (6), `tests/unit/test_tle_client.py` (+6 element-set age
tests, both time directions), `tests/scripts/test_process_band.py` (+3: outside window,
exactly at the exclusive end, no campaign), `tests/scripts/test_ingestion_scripts.py` (+4
window, lead, immutability and date-only tests), `tests/scripts/test_classify_crossref_scripts.py`
(+6), `tests/scripts/test_linking_scoring_scripts.py` (tmin/tmax on mid-exposure),
`tests/scripts/test_migrate_timeline.py`, `tests/scripts/test_audit_campaign_script.py` (3),
`tests/live/test_gaia_client.py` (+Barnard's star, live).

**Mutation proof:** 31 deliberate breaks of timeline rules (inclusive end, exclusive start,
shutter-open instead of mid, reference ≤ start, reference vs. window end, one-directional
element-set age, date-only accepted, offsets ignored, sign flip, no propagation, missing
cos(Dec), no proper-motion margin, audit tolerance/template/end, stale sets kept, mutable
window, plus 13 script-level breaks): **31/31 caught**. A further 3 migration and 2 audit-script
mutations were also caught.

**Suite:** 153 passed, 6 xfailed (known bugs scheduled in A1/A3/A6/A7), 0 failed; coverage 82%
total.

**What the audit says about today's real data (truthfully not clean yet):**
- `crossref_epoch_mismatch`: 43. Every candidate cross-referenced before T was looked up at
  OBSMJD, not mid-exposure. They'll be redone after A4 (ids change on reprocessing anyway).
- `template_not_pre_window_reference`: all 110,315 candidates use leave-one-out in-window
  templates. **This is D7 and is fixed by A4** (IRSA references built before the window).

### A1 — Stop destroying labels and links (F4) — DONE (2026-10-30)

- [x] A1.1 `process_band` processes only `downloaded` jobs; `--reprocess` must be explicit.
- [x] A1.2 `--reprocess` refuses while labels, tracklets or cross-reference results reference
      the job, unless `--force`, which re-attaches them by position (same job, ≤1.5 px).
- [x] A1.3 `tracklet_members` join table with foreign keys; `PRAGMA foreign_keys=ON`; migrate
      the 42 JSON `candidate_ids`.
- **Acceptance:** the A0.4 F4 test passes; a real dry run on a processed band changes 0 rows.
- **Design refinement (2026-10-30, before coding):** under `--force`, **tracklets are not
  re-attached by position**. A tracklet's velocity and fit were computed from the old
  detections, and remapping it onto "nearby" new candidates would invent a link nobody
  computed. Affected tracklets and their scores are deleted and reported as needing relinking;
  only labels and cross-reference results (properties of a sky position at an epoch) are
  re-attached, within 1.5 px in the same job. Readers (`score_tracklets`, dashboard) switch to
  `tracklet_members`; `link_tracklets` writes both it and the legacy JSON column. A one-time
  `scripts/migrate_tracklet_members.py` backfills existing tracklets and refuses if any
  referenced candidate doesn't exist.

- **Result (2026-10-30):**
  - `process_band.py` processes only `downloaded` by default. `--reprocess` refuses per job when
    labels, cross-reference results or tracklets depend on it. `--reprocess --force`
    re-attaches labels and cross-reference columns within 1.5 px (closest first, each new
    detection at most once; `rb_score` deliberately not carried), drops dependent tracklets and
    scores, and reports them by id.
  - Two further real bugs fixed while doing this: (a) the reference pool was the same list as
    the to-process set, so a new night's template would have ignored already-detected frames;
    (b) an exception after `DELETE` committed the half-finished replacement (no rollback). A
    failed *re*-process now keeps the old, valid candidates and the job stays `detected`, with
    the error recorded.
  - `PRAGMA foreign_keys=ON` on every connection: SQLite had never enforced the schema's
    `REFERENCES` clauses (real DB checked first: 0 violations). `tracklet_members` (FK to both
    sides, cascade from tracklets) is now authoritative; `score_tracklets` and the dashboard
    read it, and `link_tracklets` writes both it and the legacy JSON.
  - Real DB: backup `..._pre_A1.db`; 42 tracklets → 185 member rows, identical to their JSON;
    FK check clean. **Acceptance:** default reruns on test-patch-1/zr and yr4/zi processed 0
    jobs, and the whole-DB content hash was identical before and after.
  - Tests: the 2 F4 strict xfails became real tests, plus 13 new ones (refusal,
    force/re-attach, lost re-attach reported, tracklets dropped with no dangling rows,
    rollback, reference pool, FK rejects dangling member and referenced delete, cascade,
    members authoritative over JSON, migration idempotent and refusing). **Mutation pass
    16/16 caught.**
  - Dashboard: the code is updated, but the **running Streamlit server kept the old
    `transient_finder.db` module in memory** (rendered page showed `AttributeError:
    tracklet_candidate_ids`). Needs a server restart by the user; re-verify visually after.

### A3 — Bad input handling (B1, B2, B3, B9) — DONE (2026-10-30)

**Research before coding (2026-10-30), from ZTF's own documentation, not guessed:**
- ZTF Explanatory Supplement §10.4 defines the INFOBITS bits, e.g. BIT03 "IMAGE SEEING (FWHM)
  is > 5.0″". ZTF treats bits 2, 6, 7, 8, 10 and 12–20 as **fatal** (STATUS=0). In the archive
  metadata, bit 25 (≥ 33554432) means "image at this epoch is likely unusable (e.g. affected by
  clouds and/or moonlight)".
- ZTF cautionary notes (Masci): "If INFOBITS ... < 33554432 (i.e. does not contain bit 25), the
  image and catalog data are probably usable". They also confirm that OBSJD/OBSMJD/SHUTOPEN
  are the **start** of exposure (independent support for section T's mid-exposure
  convention). They state that FITS headers do *not* record bit 25, **but our real job 22
  header does (INFOBITS=33554432)**. That contradiction is recorded here, not resolved.
- Our 21 real headers: 19 have INFOBITS=0. **Job 22** (yr4 zg, 2024-12-28) has bit 25.
  **Job 20** (yr4 zi, 2025-01-04) has bit 3, measured seeing 5.43″. Seeing range 1.5–5.4″;
  MAGLIM 19.2–21.8.
- **Gate policy:** reject bit 25 and ZTF's fatal bits (ZTF's own criteria).
  `quality.max_seeing_arcsec` and `quality.min_maglim` are implemented but **disabled
  (null) until the user picks values**; job 20 is the only frame a 5″ seeing cut would
  remove.
- **Deviation:** SEEING becomes a required header key (all real headers have it) instead of
  silently falling back to 1.2″.

- [x] A3.1 Validate each FITS file before the `.part` rename; jobs get `attempts`/`last_error`
      and a bounded retry.
- [x] A3.2 Required header keys (`GAIN`, `READNOI`, `SATURATE`, `MAGZP`, `SHUTOPEN`, `SHUTCLSD`)
      or the job is marked `error` with the key's name. No silent 0.0 zero-point.
- [x] A3.3 Frame quality gate (`INFOBITS`, `SEEING`, `MAGLIM`) with thresholds taken from the
      real header distribution and agreed with the user; failing frames become
      `rejected_quality`.
- [x] A3.4 digest2 V-band correction per band (V6).

- **Result (2026-10-30):**
  - `transient_finder/quality.py`: `validate_science_file` (real FITS, 2-D image, required keys)
    and `quality_problems` (ZTF reject bits 2,6,7,8,10,12–20,25; optional seeing/MAGLIM
    cuts, disabled).
  - Downloads are validated before the `.part` rename; a previously accepted invalid file is
    replaced. New statuses: `download_error` (retried until `ingestion.max_attempts`=3) and
    `download_failed`; `jobs.attempts`. Processing errors (`error`) are never re-downloaded.
  - `seed_jobs` records ZTF-flagged frames as `rejected_quality` from the search metadata;
    they are never downloaded.
  - `process_band` checks every frame of the band once up front; only passing frames are
    processed or used as references (**B1 blast radius fixed**: the strict xfail now passes).
    Already-detected frames that fail are excluded as references and retired only under
    `--reprocess` (A1 dependency rules; `--force` reports lost labels).
  - `MAGZP`/`SEEING` required: no silent 0.0 zero-point (B2).
  - digest2 gets V-band-corrected magnitudes (`zg/zr/zi` → digest2's own g/r/i table, pinned
    by a test because it's a private function); unknown filters are refused.
  - Tests: +17 (incl. real job-22 and job-20 header values). Mutation pass: 16 caught on the
    first run. One mutant was not a real break (equivalent mutant), redone properly and caught.
    The MAGZP fallback mutation **survives alone by design**: the input gate and
    `header_value` each catch a missing MAGZP independently; removing both is caught.
  - Real data effect (applies at A4 reprocessing): **job 22 (bit 25) will be retired**; job 20
    (bit 3, seeing 5.43″) stays unless the user sets `quality.max_seeing_arcsec`.
  - Suite: 186 passed, 2 xfailed (B4 → A7, B5 → A6).

### A4 — References built before D1 (F2), then reprocess (D6) — DONE (2026-10-31)

**Incident during the real reprocess (found 2026-10-31):** HOTPANTS ran **8 h 20 min at 99%
CPU** on job 19 (yr4/zr, 2024-12-20), the first zr frame; frames normally take ~6–12 s. Stopped
by me; nothing committed (single transaction per job; DB integrity + FK check clean).
- **Root cause (reproduced, not guessed):** the zr reference is offset ~70″ from the science
  pointing, so the reprojected template has NaN edge strips (88 rows, 74 columns) plus 4,920
  interior NaN pixels (ZTF masks saturated reference pixels with NaN, Supplement §6.7 step 8).
  HOTPANTS's verbose log stalls on stamp (grid 2,0) in the NaN strip; HOTPANTS has no NaN
  handling. With NaN set to −1e10 (below HOTPANTS's documented `-tl` lower-valid default of 0),
  the same frame finishes in **5.7 s**. The difference image is clean: masked area = HOTPANTS's
  documented fill value 1.0e-30, interior median 0.09 DN, robust σ 4.1 DN.
- **Fix:** NaN template pixels → −1e10 with an explicit `-tl 0`, and **timeouts on HOTPANTS and
  SExtractor** (`detection.*_timeout_s`), so a future pathological input fails the job loudly
  instead of hanging. This was a known long-running-process gap from the review.
- **Second hazard found while testing the fix:** in a probe with hand-typed template noise
  parameters (tg 68, tr 32) and 30%/25% NaN strips, HOTPANTS **exited 0 but wrote a garbage
  difference image** (valid-pixel robust σ 1.3e7 DN), which SExtractor would have turned into
  garbage candidates. *Correction:* the same NaN pattern run through the real pipeline (derived
  noise model) gives a clean difference image (σ 2.8 vs science 5.3, mover found), so that
  scenario is not a reliable reproducer; the failure mode itself (silent garbage on exit 0) is
  real.
- **Synthetic test frames were silently producing bad difference images (found by the new
  sanity check, 2026-10-31).** At 200×200 / 15 stars, HOTPANTS leaves a garbage edge band
  (valid-pixel robust σ ≈ 2,200 DN vs 5 DN science noise). Every earlier test passed anyway
  because they only checked the bright injected mover. Measured: 300×300 marginal (σ 18.8),
  **400×400 / 60 stars sane (σ 2.81)**, the same as 600×600. Fixtures moved to 400×400; the e2e
  and HOTPANTS component tests now also assert the whole difference image passes the sanity
  check. Real frames are not affected: their candidates are under-represented near edges
  (1.9–2.8% of candidates in a 5.1% edge band).
- **Stationary-transient result restated with numbers:** leave-one-out keeps a 55-count residual
  on 1 of 3 nights (0.04% of the injected 150,796); the pre-window reference recovers
  150,730–150,955 (≤ 0.1% error) on 3 of 3. The test asserts recovered flux, not a bare
  detection count.
- **Guards, all mutation-checked:** NaN masking (unmasked → hang bounded by the 20 s test
  timeout); HOTPANTS/SExtractor timeouts (fake sleeping binary killed at 1 s); sanity check
  (noise rule and median rule each caught independently; the noise rule needed a zero-median
  garbage case, because ordinary garbage also trips the median rule). Hence a **difference-image sanity check**: the robust σ of valid diff
  pixels must be ≤ 10× the science image's robust σ (real job 19: 4.1 vs ~11 DN sky noise;
  garbage case: 1.3e7), and |median| ≤ 5× the science σ. A failing frame is marked `error`.

**A4 RESULT (2026-10-31, real data, after the incident fixes below):**
- All 6 bands reprocessed against pre-window IRSA references: 20 frames detected, 0 failures,
  ~1 min per band; job 22 (ZTF bit 25) retired. All 42 old tracklets dropped (to be re-linked
  in A6). Both labels re-attached (186751 rejected, 190229 approved); cross-reference rows
  whose detection moved > 1.5 px reported lost; 7 re-attached pre-T cross-refs cleared as
  epoch-invalid.
- **`audit_campaign.py --all`: CLEAN for both campaigns** (before: 110,315 template + 43
  cross-ref violations).
- Candidates per frame, before → after: tp1/zg 1560 → 5298, tp1/zi 6045 → 16065, tp1/zr
  7968 → 15259, yr4/zg 5436 → 13958, yr4/zi 4167 → 5168, yr4/zr 5095 → 11109. braai
  rb ≥ 0.5 is only 0.1% in every band, so the false-positive stage (H) is essential.
- **2024 YR4 (job 29):** one detection, id 200268, **1.85″** from the epoch-corrected truth,
  FLAGS=0, FWHM 10.4 px (trailed), MAG_AUTO 16.41 vs MPC 16.87 (0.46 too bright), braai
  0.0003.
- **Correction:** the "deblended into 2 fragments, mag 16.80/16.85" result reported mid-A4
  came from the run *before* NaN masking (unmasked template NaNs changed HOTPANTS's
  solution). It does not hold for the final difference image. H5's input is restated
  accordingly.
- Tests: 202 passed; A4 mutation checks all caught (incl. the guards below).

**Incident during the real reprocess (found 2026-10-31):** HOTPANTS ran **8 h 20 min at 99%
CPU** on job 19 (yr4/zr, 2024-12-20), the first zr frame; frames normally take ~6–12 s. Stopped
by me; nothing committed (single transaction per job; DB integrity + FK check clean).
- **Root cause (reproduced, not guessed):** the zr reference is offset ~70″ from the science
  pointing, so the reprojected template has NaN edge strips (88 rows, 74 columns) plus 4,920
  interior NaN pixels (ZTF masks saturated reference pixels with NaN, Supplement §6.7 step 8).
  HOTPANTS's verbose log stalls on stamp (grid 2,0) in the NaN strip; HOTPANTS has no NaN
  handling. With NaN set to −1e10 (below HOTPANTS's documented `-tl` lower-valid default of 0),
  the same frame finishes in **5.7 s**. The difference image is clean: masked area = HOTPANTS's
  documented fill value 1.0e-30, interior median 0.09 DN, robust σ 4.1 DN.
- **Fix:** NaN template pixels → −1e10 with an explicit `-tl 0`, and **timeouts on HOTPANTS and
  SExtractor** (`detection.*_timeout_s`), so a future pathological input fails the job loudly
  instead of hanging. This was a known long-running-process gap from the review.
- **Second hazard found while testing the fix:** in a probe with hand-typed template noise
  parameters (tg 68, tr 32) and 30%/25% NaN strips, HOTPANTS **exited 0 but wrote a garbage
  difference image** (valid-pixel robust σ 1.3e7 DN), which SExtractor would have turned into
  garbage candidates. *Correction:* the same NaN pattern run through the real pipeline (derived
  noise model) gives a clean difference image (σ 2.8 vs science 5.3, mover found), so that
  scenario is not a reliable reproducer; the failure mode itself (silent garbage on exit 0) is
  real.
- **Synthetic test frames were silently producing bad difference images (found by the new
  sanity check, 2026-10-31).** At 200×200 / 15 stars, HOTPANTS leaves a garbage edge band
  (valid-pixel robust σ ≈ 2,200 DN vs 5 DN science noise). Every earlier test passed anyway
  because they only checked the bright injected mover. Measured: 300×300 marginal (σ 18.8),
  **400×400 / 60 stars sane (σ 2.81)**, the same as 600×600. Fixtures moved to 400×400; the e2e
  and HOTPANTS component tests now also assert the whole difference image passes the sanity
  check. Real frames are not affected: their candidates are under-represented near edges
  (1.9–2.8% of candidates in a 5.1% edge band).
- **Stationary-transient result restated with numbers:** leave-one-out keeps a 55-count residual
  on 1 of 3 nights (0.04% of the injected 150,796); the pre-window reference recovers
  150,730–150,955 (≤ 0.1% error) on 3 of 3. The test asserts recovered flux, not a bare
  detection count.
- **Guards, all mutation-checked:** NaN masking (unmasked → hang bounded by the 20 s test
  timeout); HOTPANTS/SExtractor timeouts (fake sleeping binary killed at 1 s); sanity check
  (noise rule and median rule each caught independently; the noise rule needed a zero-median
  garbage case, because ordinary garbage also trips the median rule). Hence a **difference-image sanity check**: the robust σ of valid diff
  pixels must be ≤ 10× the science image's robust σ (real job 19: 4.1 vs ~11 DN sky noise;
  garbage case: 1.3e7), and |median| ≤ 5× the science σ. A failing frame is marked `error`.

**Resume point:** code + tests done (195 passed, A4 mutations 9/9 caught). Real reprocess:
yr4/zi done (36 s, 2.2 GB peak; both labels re-attached; YR4 = candidates 184850/184918,
deblended trail, mag 16.80/16.85 vs MPC 16.87). The other 5 bands were started in the
background with `--reprocess --force`; the log is at the session scratchpad
`a4_reprocess.log`. **Next:** check that log; classify the new candidates (braai) per band;
run `scripts/audit_campaign.py --all`; compare against `data/backups/a4_before_metrics.json`;
then A5 (Phaethon campaign; `seed_jobs --within` added and tested for per-night cones).

**Research before coding (2026-10-30):** a real reference (415/zi/c16/q1, 41 MB, 3200×3200)
was downloaded and its header read:
- **Present:** `MAGZP`, `SATURATE`, `NFRAMES` (16), `MEDSCL`/`MINSCL`/`MAXSCL` (throughput
  scale factors), `MEDFWHM` (px), `MAGLIM` (21.74), `STATUS` (1 = usable), and
  **`JDSTART`/`JDEND`, the exact time span of the input frames** (here 2018-02-24 →
  2021-02-25).
- **Absent:** `GAIN`, `READNOI`, `SEEING`, `EXPTIME`, field/CCD/quadrant keys. Reference INFOBITS
  bits mean different things (Supplement §10.5), so the science reject bits must NOT be applied
  to references; `STATUS` is the reference usability flag.
- **ZTF's own method (Supplement §6.7 step 6–7, §6.8 step 5–6):** a reference is a 5σ-trimmed
  average of N throughput-matched frames; ZTF rescales it to the science throughput with
  fg = 10^0.4(ZPsci−ZPref). HOTPANTS's kernel normalisation absorbs that factor, so no explicit
  rescale is needed.

**Decisions:**
- Template noise model for HOTPANTS: `tgain = NFRAMES × GAIN_sci / MEDSCL` (e⁻/DN),
  `treadnoise = READNOI_sci × √NFRAMES` (e⁻), `tsaturate = SATURATE_ref`. This is **derived**
  (error propagation for an average of N scaled frames, with detector GAIN/READNOI from the
  same quadrant's science header), not a published ZTF value. It is approximate because the
  trimmed average and per-frame scale spread (here 1.16–1.27) aren't modelled. It affects
  HOTPANTS noise weighting, not the subtraction itself.
- Timeline rule uses the reference's own header `JDEND`: `JDEND < window start`, else the job
  becomes `no_valid_reference` (never silently processed).
- Reference = (field, ccdid, qid, filtercode) of the science job, URL pattern V2; downloaded
  lazily by `process_band` into `raw_data_root/references/`, validated (2-D FITS, STATUS=1,
  required keys) and registered in `reference_images`.
- New `candidates.reference_image_id` / `jobs.reference_image_id`; the audit's template rule
  checks that link, not file names.
- Single-frame bands are no longer skipped (a reference doesn't need other science frames).
  Leave-one-out remains available as `--template leave-one-out`, for comparison only.

- [x] A4.1 `search_reference_images` / `reference_download_url` (V2); `references` table;
      the T3 rule enforced at selection time.
- [x] A4.2 Check reference headers for gain/readnoise/saturation/zero-point; stop if missing.
- [x] A4.3 Template = IRSA reference reprojected onto the science grid, then HOTPANTS.
      Leave-one-out stays behind a flag, for comparison only.
- [x] A4.4 Synthetic test: a source present in every frame of the window but absent from the
      reference is detected in every frame (fails under leave-one-out; this is the
      mutation check).
- [x] A4.5 **Reprocess both existing campaigns** (backup first). Re-attach the 2 labels by
      position and report which re-attached.
- **Acceptance (measured):** candidates per frame before and after; YR4 offset (with the T2
      epoch fix) and braai score before and after.

### A5 — Ground truth and validation campaigns — DONE (2026-10-31; A5.1–A5.4 all checked)

**Progress:**
- Truth file `docs/validation/phaethon_2021_01_ground_truth.json`: 34 MPC I41 observations,
  7 nights (5,4,5,5,5,5,5).
- Campaign `phaethon-2021-01` [2021-01-04T00:00, 2021-01-18T00:00) seeded with one 60″ cone
  per night, each limited to that night by `seed_jobs --within` (new, tested and
  mutation-checked). IRSA frames match the MPC record one-to-one: 34 frames, one quadrant per
  night.
- **ZTF quality gate rejected 7 frames**, all with bit 25: one each on 01-10 and 01-12, and
  **all 5 of 01-14** (INFOBITS 100663296 = bits 25+26; bit 26 is not defined in the
  documentation read, so the rejection rests on bit 25 alone). Note for the user: MPC
  *accepted* ZTF astrometry from those frames; bit 25 is driven by photometric-calibration
  metrics, so a later option is to allow bit-25 frames for position-only use. Not done
  without a decision.
- SkyBoT quadrant-sized cone (0.62°) verified live: 26 objects in 9.4 s, with V, posunc
  (Phaethon 0.05″) and rates (Phaethon 182″/h ≈ 1.21°/day). `known_objects` table +
  `scripts/known_objects.py` (truth per frame at mid-exposure, recall at ZTF's 3″) built with
  offline tests.
- 27 frames downloaded and processed against pre-window references: 0 failures, 6.4 min incl.
  6 reference downloads; braai scored 40,902 candidates; audit CLEAN.
- **Detection result (real):** our Phaethon detections agree with **MPC's own ZTF astrometry
  to a median of 0.10″ (max 0.18″) in 27/27 usable frames**. Star astrometry check, job 43:
  120 Gaia DR3 stars, median offset +0.09″/+0.07″, scatter 0.13″. Detection, WCS handling and
  the mid-exposure timeline are therefore correct end to end.
- **SkyBoT finding:** SkyBoT positions are systematically off: median 2.6″ vs MPC for
  Phaethon, ~6″ on two 01-04 frames; 5.38″ in a narrow 60″ cone vs 2.47″ in the wide cone for
  the same frame and epoch. Location I41 and geocentric 500 gave **identical** results (the
  observer location appears ignored); shifting the epoch by −69.2 s (TT−UTC) reduced the
  offset to 2.14″. astroquery sends the epoch as a bare JD in the Time's own scale (UTC here).
  The mechanism is not fully established. **Consequences:** MPC observations are the
  precise truth where they exist; SkyBoT is for identification with a radius that absorbs its
  error, not for sub-arcsecond checks. A7 must not use a 3″ SkyBoT radius; try MPC's ephemeris
  service (astroquery.mpc) as the precise alternative.
- **Recall vs SkyBoT truth (46 known objects ≤ frame MAGLIM in 27 frames):** 84.8% at 3″, 91.3%
  at 5″, **97.8% at 10″**. The only real miss is 1998 SU68 (V 19.3) on job 60 (nearest 25″).
- **Correction to V14:** MPC I41 times are NOT always shutter-open. Phaethon's are OBSMJD +
  ~15 s (mid-exposure); only YR4's submission was shutter-open. The truth comparison
  (`shift_by_rate` from each observation's own time tag) handles both; the Phaethon truth
  file's note is corrected.

**User decisions applied (2026-10-31):**
1. *ZTF bit-25 frames used for astrometry only.* Config `quality.allow_bit25_for_astrometry: true`;
   jobs/candidates get `photometry_unreliable`; digest2 receives "no magnitude" for them.
   ZTF-fatal bits still reject. **Validated on real data:** Phaethon jobs 35 and 39 (bit 25)
   detect Phaethon 0.13″ and 0.20″ from MPC.
2. *Seeing / limiting-magnitude cuts* set to **ZTF's own thresholds**: seeing ≤ 5.0″ (science
   bit 3), MAGLIM ≥ 17.5 (bits 4/5). Real effect: yr4 job 20 (5.43″) retired.

**Finding while applying them: FITS-header INFOBITS ≠ IRSA archive INFOBITS.** ZTF assigns bit 25
after archival analysis; real disagreements: jobs 35/39 header 0 vs archive bit 25; jobs 49–53
header 25 vs archive 25+26; Phaethon jobs 30/33 header 0 vs archive **bit 26 alone**; yr4 job 22
header 25 vs archive 25+26. The gate now uses **header OR archive** (`jobs.archive_infobits`,
stored by `seed_jobs`, backfilled for all 55 existing jobs, 0 not found).

**Open decision for the user: bit 26.** It is undefined in the Explanatory Supplement, the
cautionary notes and the Zubercal overview (which only says the Infobits flag "includes bit 26").
Current default: **refused** (undocumented). That affects 8 frames: Phaethon 30, 33 (01-04),
49–53 (all of 01-14) and yr4 job 22. Evidence for leniency: before being retired, jobs 30/33
gave Phaethon positions 0.13″/0.12″ from MPC. Reversible: `scripts/requeue_rejected.py`.

**User decision 2026-10-31 (3): bit 26 treated like bit 25, "keep both until we decide".**
Bit-26 frames are used for astrometry only; photometry marked unreliable. Plan / TODO:
- [x] `quality.py`: `ZTF_UNDEFINED_BIT26`; `quality_problems(..., allow_bit26_for_astrometry)`;
      when allowed bit 26 is neither "undocumented" nor rejecting; other unknown bits (e.g. 27)
      still refused; `photometry_unreliable` true for bit 25 OR 26.
- [x] Config `quality.allow_bit26_for_astrometry: true` (code default False); wire into
      `header_quality_problems` and `seed_jobs.py`.
- [x] Tests: unit policy (allowed / not allowed / bit 27 still refused / photometry flag for
      bit 26 alone = real jobs 30/33 value 67108864); ingestion test updated (bit 26 kept, bit 27
      refused, + flag-off refuses bit 26); process_band test with archive-only bit 26;
      `test_archive_only_flags_are_honoured_at_processing` now uses bit 27 for its refusal case.
- [x] Mutation check: 8/8 caught (scratchpad `run_mutations_bit26.py`). Suite: 225 passed,
      2 xfailed.
- [x] Real data (backup `_pre_bit26`): 7 Phaethon + yr4 job 22 re-queued and processed, 0
      failures; job 20 re-rejected for seeing. **Phaethon vs MPC: 34/34 frames within 1″,
      median 0.10″, max 0.20″**; new frames 0.06–0.13″. Magnitudes confirm the flag: 01-14
      (bits 25+26) are 0.9–1.4 mag off MPC, 01-04 (bit 26 only) −0.13/−0.18. Audit CLEAN.
      Recall vs SkyBoT at 10″: Phaethon 53/54 (only miss still 1998 SU68 job 60).
- **New finding (first YR4 recall run): 20/27.** YR4 itself is "missed" on job 29 only because
  SkyBoT's YR4 position is ~255″ from MPC (our candidate 492271 is 1.85″ from MPC truth). 1999
  RV188 on the same job is 92″ off; not yet explained. SkyBoT truth is therefore unusable for
  fast NEOs and needs investigation before H2/H3 use yr4 known objects (try MPC ephemerides).

**Current real state:** Phaethon 27 frames detected (2 astrometry-only), 7 refused; yr4 11
detected, 2 refused; test-patch-1 8 detected. **Phaethon vs MPC: 27/27 within 1″, median 0.10″,
max 0.20″.** Recall vs SkyBoT truth 46/47 at 10″. Audit CLEAN for all three campaigns. 221 tests
pass; every new policy rule mutation-checked.

- [x] A5.1 **C1 Phaethon, 2021-01-04T00:00 → 2021-01-18T00:00 UTC** (main). Region = cones at
      Phaethon's MPC positions per night: validation-only "follow the object" mode, while
      production mode stays a fixed patch. Seed, download and process with the full pipeline.
      Estimated ~35 frames + references ≈ 1.5–2 GB; free space checked first.
- [x] A5.2 **C2 YR4, 2024-12-20 → 2025-01-05** (secondary): single-frame trail detection only
      (V10, V11).
- [x] A5.3 Truth tables: the MPC observations of the target (converted to mid-exposure, T3),
      plus SkyBoT objects per frame brighter than `MAGLIM` (one query per frame) in a
      `known_objects` table. These provide recall for every stage and the source of automatic
      labels.
- [x] A5.4 Detection recall per frame: target recovered (yes/no, offset) and the fraction of
      known objects recovered.

### H — False-positive elimination: classical algorithms, then AI (user requirement)

The original design's step 4 ("heuristic filters → fine-tuned CNN → anomaly score") was never
built. Only pretrained braai scoring was wired, and it was never evaluated. This section builds
the whole stage.

- [x] H1 **Classical filters**, each an existing, documented technique; each stores a
      per-candidate `rejection_reason`; each can be switched on or off in config:
  - ZTF's own bad-pixel/mask image per frame (`mskimg`; existence at IRSA verified first);
  - SExtractor `FLAGS` (saturated, truncated, blended);
  - cosmic rays via the L.A.Cosmic algorithm (`astroscrappy` package; license checked);
  - PSF-consistency check: FWHM against the frame's `SEEING` (rejects too-sharp hits and diffuse
    smudges), **with elongated-but-consistent trails routed to H5, not rejected**;
  - dipole check: strong negative lobe next to the positive one in the diff (misalignment);
  - proximity to bright or saturated Gaia stars (radius scaled by magnitude);
  - CCD-edge margin; minimum signal-to-noise;
  - streak mask from section S (candidates on satellite streaks).
- [x] H2 **Measure every filter on the truth tables**: fraction removed overall and **truth
      objects lost** (target: none lost, and any loss reported, not hidden). braai is evaluated
      the same way: score distribution of truth vs. rejected candidates (ROC curve), before
      any fine-tuning.
- [x] H3 **Automatic labels + review (D4)**: real = position-and-motion match to a known
      object; bogus = rejected by an unambiguous H1 filter (mask, cosmic ray, dipole on a star).
      The dashboard gets a review queue of a stratified sample (~300, size agreed with the
      user); label agreement is reported.
- [x] H4 **Fine-tune braai** — DONE, NOT DEPLOYED (2026-10-31, models/braai_ft/v1/metrics.json): 54 frames split by
      frame (every 3rd held out; validation frames inside the training side), seed 20261031; positives = 64 auto-real +
      ~2,500 injected point sources (science AND difference, frame PSF), negatives = auto-bogus. Held-out results,
      pretrained -> fine-tuned: injected recall at 0.5 39% -> 96%, injected-vs-bogus AUC 0.92 -> 0.99, bogus kept at
      0.5 1.1% -> 2.4%; OPERATIONAL (21 real known objects vs 21,101 other H1-passed candidates): AUC 0.923 -> 0.919,
      real kept at 1% of the rest 15/21 -> 19/21, at 5% 17/21 -> 19/21. The pre-set deploy rule (operational AUC
      higher AND real kept at 1% not lower) is not met (AUC -0.004 on 21 real objects), so pretrained stays; the
      decision is the user's. braai is used only for the tracklet confidence tier (A6.3).
      Original item: split by frame (no frame in both train and test); fixed seeds;
      held-out precision/recall versus pretrained; versioned models in
      `models/braai_ft/<version>/`; deployed **only if** it beats pretrained on the held-out
      set, otherwise reported as-is.
- [x] H5 **Trailed sources** (fast movers like YR4): braai learned from point sources, so trails
      take their own path: fit trail length and angle → motion vector → SkyBoT match on
      position **and** motion. YR4's trail is the real fixture.
      **Real input from A4 (final, 2026-10-31):** with the NaN-masked reference, YR4 is ONE
      trailed detection (FWHM 10.4 px, 1.85″ from epoch-corrected truth) with MAG_AUTO 16.41
      vs MPC 16.87. Trail photometry/centroiding needs a trail-aware method (the AUTO aperture
      sized for a point source is the suspect). An earlier report of a 2-fragment split came
      from an unmasked-NaN run and is withdrawn. H5 still has to handle fragmented trails in
      general, since deblending can split long trails.
#### H5 — implementation TODO (2026-10-31)

Model: a uniform segment of length L convolved with the PSF has second moments A² = L²/12 + σ²
(along) and B² = σ² (across), so **L = √(12(A² − B²))**, angle = THETA_IMAGE, sky position angle
from the frame WCS, **rate = L·pixscale / EXPTIME** (direction ambiguous by 180° from one frame).
- [x] H5.1 `transient_finder/trails/measure.py`: trail parameters; fragment merging along the axis
      (corridor half-width ~ seeing, gap ≤ 1.5 seeing, angle agreement for elongated fragments);
      stadium-aperture trail photometry with an aperture correction measured on the empirical PSF.
- [x] H5.2 `trails` table + `scripts/measure_trails.py --campaign`.
- [x] H5.3 Injection validation in real diffs: recovery after merging by length, length / angle /
      flux error - versus MAG_AUTO.
- [x] H5.4 YR4 (job 29): length and PA vs MPC's two trail-end positions (10.1″ apart in 30 s),
      magnitude reported against both MAG_AUTO and MPC (which source is right is not assumed).
- [x] H5.5 Motion match: trail rate/PA vs SkyBoT RA_rate/DEC_rate (A7.2 uses it).

- [ ] H6 (DEFERRED - optional, to be scoped with the user, per the plan) Anomaly score (original design): after H4, as a research item, for candidates that
      pass the filters but match no known class. Optional; scoped with the user then.
- **Tests:** a synthetic case per filter (saturated star, cosmic ray, dipole, edge, streak,
      genuine point source that must survive), each mutation-proven; training-pipeline test on
      a tiny dataset; no test only checks that scores lie in [0, 1].

#### H1 — research findings and implementation TODO (2026-10-31)

**Sources read (ZTF Explanatory Supplement, local copy in the scratchpad):**
- §10.3 `_mskimg.fits` bit definitions: 0 aircraft/satellite track, 1 SExtractor detection,
  2 low / 3 high responsivity, 4 noisy, 5 ghost from bright source, 6 charge-spill ghost,
  7 pixel spike (possible radiation hit), 8 saturated, 9 dead, 10 NaN, 11 PSF-extracted source,
  12 halo from bright source. "Uncontaminated" = `mask & 6141 == 0` (bits 0,2-10,12).
  Verified live: `_mskimg.fits` exists at IRSA beside each `_sciimg.fits` (HTTP 200, ~19 MB).
- §4 step 19 (ZTF's own candidate vetting): edge distance, S/N > 5, elong ≤ thres, nneg/nbad in
  a 5×5 stamp, `sumrat` = Σp/Σ|p| of the 3×3-median-filtered 5×5 stamp (noise: ±0.25 at 1σ;
  → 1 for clean signal; dipoles cancel). Threshold values for nneg/sumrat/edge are NOT given.
- §9 alert-packet cuts: S/N ≥ 5, nbad ≤ 4, fwhm ≤ 7 px, elong ≤ 1.6 (purity: nbad = 0,
  fwhm ≤ 5, elong ≤ 1.2).
- SExtractor manual FLAGS: 1 neighbours, 2 deblended, 4 saturated, 8 truncated (edge),
  16 aperture data incomplete/corrupted, 32 isophotal data incomplete, 64/128 memory overflow.

**Design:** metrics are computed once per candidate and stored (`candidate_metrics`); filters
are thresholds over stored metrics (config), so H2 can sweep thresholds without recomputing.
Each failing filter is recorded in `candidates.rejection_reason` (`;`-joined, `''` = passed,
NULL = not filtered yet). Elongated sources that are otherwise clean are NOT rejected for
elongation/FWHM: `candidates.trail_candidate = 1` and they go to H5.
Thresholds: ZTF-documented ones as published; the undocumented ones (sumrat, nneg, minimum
FWHM, edge) calibrated by **fake-source injection into our real difference images** (keep ≥ 99%
of injected point sources), never tuned on the truth objects H2 measures with.

**H1 incident (found while prototyping metrics, 2026-10-31): HOTPANTS fill-value leak.** On job
43, 272 of 780 candidates had FWHM 0 and S/N up to 10^5: |diff| ~ 1e8 in 88,505 "valid" pixels
(job 29: 246,382 px, 666 of 1,348 candidates). Cause, established by experiment: HOTPANTS keeps
an output pixel when >= 99% of the kernel weight is on good template pixels (`-kfm 0.990`), so up
to 1% of our invalid-template value (-1e10) leaked in, 2-12 px from no-data pixels. It needs a
broad kernel (reference sharper than science): synthetic equal-PSF frames do not leak; with a
sharper reference -1e10 leaks 3,215 px and -1.0 none. Fix: `TEMPLATE_INVALID_VALUE = -1.0`
(still below `-tl 0`; real template pixels are never negative, measured), plus a physical bound
in `check_difference_image` (no valid |diff| above science + template saturation), which the
robust-sigma checks could not see. Tests: real-HOTPANTS leak fixture and the bound, both
mutation-proven. All 54 frames reprocessed (0 failures, 2/2 labels re-attached): Phaethon
candidates 49,012 → 28,550, test-patch-1 104,568 → 103,806, yr4 138,423 → 137,633; YR4,
Phaethon and the other known objects unchanged (≤ 0.04 mag); **Phaethon vs MPC 34/34 within
1″, median 0.09″, max 0.18″**; audit CLEAN.

- [x] H1.1 `transient_finder/filtering/metrics.py`: nbad (mask & 6141, plus invalid template
      pixels), nneg, sumrat, snr, elong, fwhm, mindedge, mask OR, cosmic-ray pixels, nearest
      bright Gaia star. Pure functions over arrays; unit tests with hand-computed stamps.
- [x] H1.2 `filtering/filters.py`: config thresholds → reasons + trail routing. Tests per filter
      (saturated star, CR, dipole, edge, low S/N, trail survives, clean point source survives).
- [x] H1.3 mskimg download (validated like science frames) + `astroscrappy` (BSD-3, add to
      requirements.txt) + Gaia bright stars per frame.
- [x] H1.4 `scripts/filter_candidates.py --campaign` (idempotent; `candidate_metrics` table).
- [x] H1.5 `scripts/calibrate_filters.py`: injection into real diffs → thresholds, reported.
- [x] H1.6 Run on all 3 campaigns (mutation check of the filter rules: see H-results).

#### H1/H2 results (real, 2026-10-31)

- **Injection calibration** (54 frames, 8,100 points + 2,700 trails, empirical PSF per frame):
  point recovery 78% at S/N 5-7, 98% at 7-10, >= 99.5% above 10. **6.7% of genuine point sources
  have elong > 1.6** (ZTF's alert cut would reject them; here they become trail candidates).
  **Trail recovery falls with length: 100% (5-10 px), 88% (10-20), 56% (20-30), 43% (30-40)** -
  long trails are split by deblending: fragment merging is required in H5. Thresholds written to
  config with their source (most permissive per-campaign value: min_sumrat 0.21, max_nneg 13,
  min_fwhm_ratio 0.475, max_trail_b_ratio 1.79). sumrat's 1st percentile varies by frame from
  -1.0 to 0.88: a fixed cut costs faint sources unevenly (recorded, not hidden).
- **Bright-star zones** measured from candidate density around 30k Gaia stars: G<=8 60", 8-10 40",
  10-12 13", 12-13 10", 13-16 4" (monotonic). A masked saturated core is "inconclusive", never the
  end of a zone (first version stopped there and gave radius 0 for the brightest stars - fixed, test).
- **H2 Phaethon campaign:** 28,550 candidates -> 2,185 pass every filter (7.7%); truth 47/51 kept.
  **All 34 MPC Phaethon detections pass.** Lost, named: 1998 SU68 x2 (edge zone), 1998 XJ62 and
  1999 XG134 (S/N < 5 = ZTF's cut, and elongated beyond the trail width). Largest removers: bright
  star 56%, psf_shape 58%, low_snr 36%, dipole 27%, edge 23% (overlapping).
- **braai (pretrained):** AUC truth-vs-rest 0.96, but at rb >= 0.5 only 36/51 truth kept: it scores
  Phaethon ~0 on the bits 25+26 frames (jobs 49, 52, 53) and the faint 1999 XG134 ~0 everywhere.
  **Decision A6.3: no per-detection braai pre-filter.**
- Two YR4 masks failed on a transient DNS error and were recomputed (mask metrics NULL, never
  'clean', until then).

#### A6 results (real, 2026-10-31)

- **Phaethon tracklet on all 7 nights, with every one of its detections (4-5 per night); digest2
  NEO = 100 every night (A6.5).** Known-object linking: 10/10 linkable object-nights linked
  (Phaethon x7, Philippina, 1999 XG134 x2).
- **Arc:** Phaethon chained over all 6 nights 01-10..01-17 (29 points, NEO 100); 01-04 is 6 days
  earlier (> max_gap 3 d). First run skipped 01-12 (greedy best-score chaining let 10->13 take the
  slots) - fixed: shortest gaps first; mutation-proven test. 1999 XG134 arc 01-12..13.
- **Unmatched nightly tracklets: 26 (Phaethon campaign), 1,404 (test-patch-1, 3 frames per night).**
  test-patch-1's count matches the chance-alignment estimate for 3-point lines at its density
  (~3,300 inputs/frame: ~3e5 seeds x 0.0033 chance third hit ~ 1,000). digest2 calls almost all of
  them NEO = 100 - it cannot separate single-night tracklets. **Tracklet-level braai does:** all
  real Phaethon/Philippina tracklets have >= 2 members with rb >= 0.5, 0 of 26 unmatched have one
  -> `confidence` high/low tier (review ranking, nothing deleted). test-patch-1: 1,404/1,404 low.
- yr4: <= 2 frames per night -> no tracklets possible (single-frame trails are H5's job).
- Runtime: Phaethon 2 s / 111 MB; test-patch-1 arcs 206 s -> 0.6 s with a flat-sky pre-screen
  (results identical: 3 arcs).

### A6 — Linking that can find asteroids (F1)

- [x] A6.1 Within-night linking over every frame of a quadrant that night, same or different
      filter (V3, V12): 0–1°/day (configurable, extendable within the memory gate), any
      direction, at mid-exposure epochs.
- [x] A6.2 Stationary-source rejection before linking (coincident across epochs or with
      reference sources); those candidates go to the stationary-transient path.
- [x] A6.3 Pre-filter from H1, plus braai if H2 shows it separates truth from noise.
- [x] A6.4 Across-night linking of nightly tracklets by predicted position, then digest2 on the
      combined arc.
- [x] A6.5 digest2 validated on the truth objects (Phaethon should score as NEO-class).
- [x] A6.6 Idempotent re-runs keyed by (campaign, night, config hash).
- **Acceptance (measured, baseline):** Phaethon's tracklet recovered on each night with ≥3
      frames; cross-night arc linked; recall and false-tracklet count against the truth
      tables; runtime and peak RAM.

#### A6 — design and implementation TODO (2026-10-31)

**Correction to A6.1's speed range:** Phaethon itself moves 182″/h = 1.21°/day (A5), so
0–1°/day would miss the main target. Default v_max = 2.0°/day (configurable); v_min = 0.05°/day.

**Within-night (A6.1):** a constant-velocity linker in the MOPS findTracklets style (Kubica et
al. 2007), deterministic and transparent; the cross-night find_asteroids Hough path is kept but
not used for nights with a few frames. Per night, all frames (any filter, any quadrant) are
projected to one tangent plane (arcsec). Seeds = detection pairs in two frames with
v_min·Δt ≤ separation ≤ v_max·Δt (KD-tree). Each seed predicts its position in every other
frame; the match radius is propagated from the per-position error σ_pos:
r_k = n_σ·σ_pos·√(w_a² + w_b²), w = the two-point interpolation weights (grows when
extrapolating). Accept ≥ `min_points` detections in distinct frames, least-squares line,
RMS ≤ `max_rms_arcsec`. Greedy de-duplication (most points, then lowest RMS): each detection is
in at most one tracklet.
**Inputs (A6.3):** candidates that passed H1 (`rejection_reason = ''`, trail candidates
included), braai only if H2 shows it separates truth.
**Stationary (A6.2):** a detection with a counterpart within r_stat in a frame of the same night
at least r_stat/v_min later is `stationary = 1` and goes to the stationary path (A8.2), not the
linker. Same-night only: across nights, the chance that a real mover passes within 1.5″ of an
unrelated detection reaches a few % (measured density), which would lose real movers.
**Cross-night (A6.4):** two nightly tracklets ≤ `max_gap_days` apart are linked when their
predictions at the midpoint time agree. Under constant acceleration both predictions are
exactly p_a + v_a·Δt/2 (the acceleration terms cancel), so the tolerance needs only the fitted
velocity errors: n_σ·√(σ_va² + σ_vb²)·Δt/2 + floor. The velocity change must also be within
n_σ·σ + `max_accel`·Δt. Pairs are chained greedily (best normalised mismatch first; at most
one link forward and one back), then digest2 runs on each nightly tracklet and each arc (A6.5).
**Idempotency (A6.6, review B5/B6):** a `linking_runs` row per (campaign, night, kind,
config hash); a re-run with the same hash is a no-op, a changed config replaces exactly that
night's tracklets. Commit per night.

- [x] A6-a schema: tracklets gain campaign_id, night, kind, linker, config_hash, rms_arcsec,
      ra_rate/dec_rate (″/h), sigma rates, n_frames, filters; `tracklet_links`; `linking_runs`;
      candidates.stationary.
- [x] A6-b `linking/intra_night.py` (pure, arrays in → tracklets out) + tests: synthetic
      movers at 0.1–2°/day with noise detections, stationary rejection, de-duplication,
      speed limits, different filters in one night.
- [x] A6-c `linking/cross_night.py` + tests (constant-acceleration arc links; wrong velocity
      refused; gap limit).
- [x] A6-d `linking/run.py` + `scripts/link_campaign.py` (idempotent) + digest2 scoring of
      both kinds; script test.
- [x] A6-e Real: Phaethon nightly tracklets each night, arc, digest2 class; known-object
      linking recall; false-tracklet count; runtime and RAM. Dropped tracklets re-linked
      (test-patch-1 / yr4).

### S — Satellites (own section; D2, D3)

- [x] S0 Mini-research before choosing a streak detector, comparing existing tools on real
      ZTF frames: DeepStreaks (Duev et al., built for ZTF streaks), `acstools.satdet` (STScI),
      ASTRiDE, and probabilistic Hough on the diff image (scikit-image). Criteria: recall on
      injected streaks, false streaks per frame, runtime, license. The choice is reported to
      the user before building.
**S0 result (2026-10-31, docs/validation/streak_detector_comparison.json):**
- Real streaks: ZTF's own aircraft/satellite mask (bit 0) marks streaks on 7/54 frames but only
  part of each (45-87% of the length our detector finds; job 31: the fading half of a 3,139 px
  frame-crossing streak is unmasked - verified on the image and by measuring the diff along the
  line: 294 -> 7 DN).
- **acstools.satdet** (STScI, HST/ACS): 0/36 injected, 0 real streaks found on 6/7 frames with
  its defaults; keeps only one (modal) angle per image; unseeded Hough. Excluded.
- **ASTRiDE**: not distributed on PyPI (GitHub only) - excluded (supply chain). **DeepStreaks**:
  a classifier for ZTF's own streak cutouts, not a detector - excluded.
- **Ours** (Hough on the difference image, fixed seed): all 7 real-streak frames; injected recall
  0% (0.3-0.7 sigma/px), 50% (0.7-1.5), 71% (1.5-3), 64% (3-5; n=11); **0 false streaks on 12
  clean frames**; 0.44 s/frame. Found and fixed on the way: (1) merging anchored on the first
  segment's angle split long streaks -> line re-fitted through all pieces; (2) one Hough
  segment minimum for pieces and streaks lost faint streak halves -> separate settings;
  (3) row/column-aligned lines (bad columns, jobs 54/58) excluded; width <= 4 x seeing.
- **Choice: ours + ZTF bit 0 (union).**

- [x] S1 Space-Track client: the user registers; credentials come from env vars or a local
      untracked file and never appear in code or logs. Respects Space-Track's published rate
      limits and terms (read before coding). Historical element sets are cached per campaign.
      Mini-research on how fast orbit-prediction error grows with element-set age justifies
      `max_tle_age_days`.
- [x] S2 Streak detection per frame → `streaks` table: endpoints, width, length, brightness,
      exposure interval.
- [x] S3 Streak classes by length versus physically plausible rates: long streaks are
      satellites, aircraft or meteors (satellite section); short trails are fast asteroids,
      handed to H5, **never masked** (YR4 must survive: fixture test).
- [x] S4 Masking: a dilated streak footprint becomes the frame's streak mask; candidates on it
      are flagged `on_streak` and excluded from non-satellite paths. **Display**: non-satellite
      tabs show the masked pixels filled with local background; the satellite tab shows the
      original image.
- [x] S5 Identification: predict each satellite's track over the exposure from Palomar using
      the time-valid element set (T3); match predicted and detected segments by distance and
      angle; label with the name or `unidentified`; the user confirms in the dashboard.
- [x] S6 Satellite tab: frame thumbnail with detected streak and predicted track overlaid,
      name, confidence, and confirm/relabel buttons.
- [x] S7 Tests: injected-streak recall by length and brightness; YR4 trail not masked; masked
      candidates excluded; element-set selection at the age boundary; Space-Track client with
      mocked HTTP; one opt-in live test.
- **Acceptance (measured):** streaks detected per frame in all 3 campaigns; fraction
      identified; the user reviews a sample.

#### S results (real, 2026-10-31)

- S1: Space-Track rules read and enforced (< 20/min, < 200/h self-limits; gp_history downloaded once
  per window, `.complete` marker). **Found: a 500,000-row cap per query** - both first downloads
  stopped mid-catalogue (NORAD 42140 / 45151); completed by NORAD-ordered pagination re-fetching only
  the one boundary object (2021: 666,032 sets / 19.7k valid objects; 2024: 1,071,137 / 27.0k incl.
  Starlink). Alpha-5 catalog numbers ('T0000' = 270000) parsed. `max_tle_age_days` 3 justified
  (SGP4 ~1 km/day, Levit & Marshall 2011).
- S2-S4: 9 real streaks (7 Phaethon frames, 2 YR4), each one clean line; candidates on them flagged
  `on_streak` (127 + 29) -> H1 filter `satellite_streak`, no truth object lost. Found and fixed:
  background gradients (job 34: 68 false streaks) -> 32-px block background removal; bright-star
  bleed columns (test-patch-1: 7 false) -> reject streaks with > 30% of their footprint on ZTF
  saturated/halo/ghost bits (real streaks 0.00, artifacts 0.69-0.95); streak width measured by
  half-maximum crossings (second moments read a 1x-seeing line as 5x). Re-detection keeps
  identification and user labels. YR4 (10 px trail) never masked.
- **S5: 7 of 9 identified** - CZ-4B DEB, IRIDIUM 39, PSLV R/B, ORBCOMM FM 22, STARLINK-1031,
  FREGAT R/B, NSS 806 - cross-track 0.0-0.72', direction 0.04-0.38 deg, element sets 0.02-0.32 d old.
  STARLINK-1031 was only found after the truncation fix. Unidentified: job 38 (478 px) and job 53
  (319 px, ours only) - for the user's review in the Satellites tab.

#### A7 / H3 results (real, 2026-10-31)

- A7.1: 20 Phaethon-campaign candidates through the OLD live per-candidate path vs the batched
  local matching: **Gaia star 20/20 and SkyBoT object 20/20 identical**; old 135 s/candidate,
  new 0.08 ms/candidate (whole campaign 2.3 s). The old path's per-candidate SkyBoT positions for
  Phaethon were 6" off (frame cone: 2.4") and it labelled them `known_asteroid_distant`.
- A7.2: the review's 65% `known_asteroid_distant` statistic is gone with the category. Now:
  Phaethon 53.2% known_star, 46.2% unmatched, 0.4% satellite_streak, 47 known_asteroid (position
  AND motion; SkyBoT vs tracklet rates agree 0.2-1.1%), 5 asteroid_nearby_unconfirmed; yr4 22
  unconfirmed (<= 2 frames per night: no motion measurable); test-patch-1 16 confirmed, 273
  unconfirmed.
- A7.3 / review B4: per-candidate errors isolated in the old script (strict xfail removed).
- **Correction:** the A5 Phaethon-campaign recall 53/54 was inflated - two "detections" of 1998 SU68
  were fill-value leak garbage (MAG_AUTO 5.0 / 99, FWHM 0, flux 3e8 / -6e7). True: **51/54**.
  test-patch-1 (first SkyBoT run): 232/251.
- H3: automatic labels real 64 / bogus 25,732 / satellite 156; review queue 300 (seed 20261031,
  7 strata); the 2 earlier user labels: 1 agrees, 1 user-approved candidate is auto-bogus.

### A7 — Cross-referencing that scales and means something

- [x] A7.1 One SkyBoT query (from A5.3) and one Gaia query per frame, then local matching;
      results checked identical to the old per-candidate path on the same candidates; wall
      time measured.
- [x] A7.2 `known_asteroid` requires position **and** motion agreement (`RA_rate`/`DEC_rate`,
      convention verified); proximity alone becomes `asteroid_nearby_unconfirmed`. The 65%
      statistic (#15) is recomputed and reported.
- [x] A7.3 Per-candidate error isolation with attempts; survivors only.

### A8 — Dashboard: movement over time, separate sections

- [x] A8.1 **Movers**: per tracklet, a within-night sequence strip (e.g. Phaethon's 5 frames,
      3.5 min apart) and a cross-night strip; fixed sky centre; detected position circled;
      fitted trail drawn for trailed objects; optional animated blink (GIF via Pillow). Streaks
      masked as in S4.
- [x] A8.2 **Stationary transients**: recurring position, no Gaia star, light-curve strip.
- [x] A8.3 **Satellites**: S6.
- [x] A8.4 **Label review queue** (H3); candidate lookup by id.
- [x] A8.5 Campaign selector: everything filtered by the campaign window (T3).
- [x] A8.6 `AppTest` per tab (tests/dashboard/test_app.py) + screenshot check on the user's server (2026-10-31): Movers shows Phaethon's 01-13 tracklet correctly. The check FOUND A BUG: the Satellites tab drew the predicted track from the shutter-open/close positions (tens of degrees off-frame, where the TPV distortion gives NaN/garbage) - now a dense in-frame predicted path is stored (pred_track_json, whole exposure sampled at 0.02 s) and drawn; all 7 tracks pass both streak ends within 0-23 px (Starlink 54 px = its 0.72' offset); tests cover both ends.

### A9 — Structure and coverage

- [~] A9.1 PARTIAL: all new stages are library modules with thin scripts (filtering, trails, streaks, linking, crossref.batch, labels, pipeline); the legacy scripts (process_band, seed_jobs, download_pending, cross_reference) still hold their logic - left in place under their characterisation tests rather than moved without need. Script logic moves into `transient_finder/pipeline/`; scripts become thin
      command-line wrappers, under the A0.4 tests.
- [x] A9.2 Remaining fixes: B5/B6 (idempotent linking, commit per tracklet), B7 (RA
      wraparound and cos(Dec) in candidate box and tiling), B8 (retention never deletes a
      file still referenced in the DB; dry run only).
- [x] A9.3 Coverage ≥80% library (D5), measured at every step; every scenario in the review's
      bad-data table has a mutation-proven test.

### A10 — Ready to run unattended

- [x] A10.1 `run_pipeline.py --campaign <name>`: every stage, resumable.
- [x] A10.2 Lock file per campaign; logs in `logs/` with rotation; `runs` table shown in
      Progress.
- [x] A10.3 `README.md`.
- [x] A10.4 Soak test: `run_pipeline.py --soak` on all 3 campaigns - second run UNCHANGED (content signature: candidates, labels, tracklets, trails, streaks, known objects). Final state 2026-10-31: 345 tests pass, coverage 91%, audit CLEAN, Phaethon 34/34 within 1" of MPC (median 0.09") and all 34 pass H1.
- [ ] A10.5 launchd: only when the user asks (not asked).

## Corrections this amendment makes to earlier documents

- `implementation_plan.md` attributed YR4's non-stellar shape and its 4.80″ offset to template
  quality. V11 and V15 show it is mostly a **trail** plus a **time-convention mismatch**. The
  braai score of 0.0001 is consistent with braai never having seen trails, so it is not
  evidence that braai fails on our point sources. That remains untested until H2.
- The review's F1 statement "same-night revisits" holds only for our first two windows (V3);
  Phaethon's window has same-filter sequences (V12).

## Risks

- **Noise in linking** (~23k candidates per night): mitigated by H1, A6.2 and A6.3; recall and
  false-tracklet counts will show whether that's enough, and the result is reported honestly
  either way.
- **References missing or after D1** for some quadrants: those frames are refused, never
  silently processed with an invalid reference (V13 shows this happens).
- **Space-Track access** depends on the user's registration and its terms; the satellite
  section can detect and mask streaks without it, but can't name them.
- **Fine-tuning may not beat pretrained braai**; it is deployed only if it does on held-out
  data.
- **Validation "follow" mode** (A5.1) differs from production fixed patches: it is used only to
  collect the target's frames, and the pipeline code paths are the same.
- **A9 refactor regressions**: mitigated by the A0.4 characterisation tests.
