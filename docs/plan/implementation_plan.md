# Transient Hunter — Implementation Plan & TODOs

Status as of 2026-10-30. Builds on the research in `docs/research/transient_hunter_plan.md` —
read that first for *why* each tool was chosen; this doc is the *build order* plus risks.

**Full project review (2026-10-30): see `docs/plan/review_2026-10-30.md`** — several phases
marked DONE below have critical gaps found there (F1–F4) that this file's checkmarks predate.
**Fix plan: `docs/plan/amendment_2026-10-30.md`** (Amendment 1, APPROVED 2026-10-30).
**Correction (amendment V11/V15):** the YR4 candidate's non-stellar shape and 4.80″ offset
described below are mostly a real motion trail plus a time-convention mismatch (mid-exposure vs
MPC's shutter-open time; corrected offset 1.84″), not primarily template quality.

Project-wide paths and tunable thresholds (storage root, retention, cross-reference match radii,
find-asteroids RAM cap) live in `config/project_config.yaml` — edit values there, not scattered
constants in code.

**Testing strategy (decided 2026-10-30, established in Phase 1):** three layers, not one.
1. **Unit tests** (`tests/unit/`, pytest, no network) — pure logic: URL building, retry/backoff,
   SQLite schema/idempotency, config loading. Run by default (`pytest`).
2. **Live tests** (`tests/live/`, pytest, real network) — thin opt-in tests against real external
   services (ALeRCE, IRSA, and later SkyBoT/CelesTrak/Gaia), marked `@pytest.mark.live` and
   excluded by default via `pytest.ini`'s `addopts`. Run explicitly with `pytest -m live`. Never
   loop these — CelesTrak in particular has a documented rate-limit/IP-ban rule.
3. **E2E synthetic-data tests** (`tests/e2e/`, pytest, no network) — full-chain pipeline logic
   validated against known synthetic ground truth (injected tracklets/sources), not real
   astronomical truth. Each phase that already did synthetic validation as a throwaway
   `experiments/*_test/` script (find-asteroids, reproject) should port that validation into this
   structure when that phase's real code is built — don't leave it as a one-off script once the
   real module exists.

Progress is tracked by checking off items in place in this file as work completes, per project
convention — don't create a separate status doc.

## Phase 0 — Environment & project skeleton

- [x] Single consolidated Python 3.12 `.venv` for the whole project (not split by tool) —
      done, verified zero dependency conflicts across digest2/find-asteroids/tensorflow/tf-keras.
- [x] `meercrab/` vendored (real weights pulled via `git lfs smudge`, checksum-verified).
- [x] HOTPANTS built from source with documented patches; SExtractor via `brew install`.
- [x] **Pin TensorFlow/tf-keras exactly: `tensorflow==2.19.1` + `tf-keras==2.19.0`**, not latest
      (2.21.0) — `tensorflow-metal` 1.2.0 fails to load against TF 2.20+. Confirmed working with
      the whole stack (digest2/find-asteroids/braai) after downgrading; GPU benchmark done
      (2.3× speedup over CPU, see research doc §3a follow-up). This is a hard pin, not a
      "latest is fine" situation — re-check `tensorflow-metal` compatibility before ever bumping
      TensorFlow.
- [x] `reproject` (pip, prebuilt wheel, no build risk) chosen and verified for the WCS-alignment
      step needed before HOTPANTS — replaces SWarp (which has no Homebrew formula and would have
      been a second from-source build risk like HOTPANTS). Reference template itself is just
      `numpy.median()` across the `reproject`-aligned stack.
- [x] SQLite WAL-mode concurrency pattern (daemon writer + dashboard reader/writer) confirmed
      safe under real concurrent load test — no single-writer restriction needed.
- [x] HOTPANTS build given a permanent home at `tools/hotpants/` (moved from
      `experiments/hotpants_build/hotpants/`), with both source patches committed as a real patch
      file (`tools/hotpants/apple-silicon.patch`) + `tools/hotpants/README.md` documenting the
      from-clean-clone build steps — reproducible, not just prose.
- [x] `requirements.txt` created at project root, pinning all verified direct dependencies —
      critically `tensorflow==2.19.1` + `tf-keras==2.19.0` with an inline comment explaining why
      that pin is load-bearing (tensorflow-metal breaks above 2.19.x). astroquery/skyfield/
      streamlit intentionally left unpinned-for-now with a comment, since they're not installed
      yet (added when their phase starts).
- [x] On-disk project layout decided: `config/project_config.yaml` is the single source of truth
      for paths/thresholds (raw-data root, retention, cross-reference radii, find-asteroids RAM
      cap) — see below. Raw FITS/cutouts/difference images live on external storage
      (`/Volumes/Extra-HD/workspace/Transient-Finder-Raw-Data`), not the laptop's internal disk —
      decided after discovering the originally-proposed external volume
      (`/Volumes/Data-backup2`) was at 99% capacity (8.1GB free) at decision time; the chosen
      volume has 927GB free. SQLite file, model checkpoints, and logs stay inside the project
      workspace (internal disk) since they're small and need to survive external-drive
      unmount/disconnect.

## Phase 1 — Data ingestion (one patch, a few nights) — DONE (2026-10-30)

- [x] `transient_finder/ingestion/alerce_client.py` — ALeRCE cone search wired (discovery/
      sanity-check, non-blocking). `transient_finder/ingestion/irsa_client.py` — IRSA metadata
      search + real FITS download, URL pattern confirmed live (HTTP 200) before coding.
- [x] SQLite `jobs` table (`transient_finder/db.py`), seeded via `scripts/seed_jobs.py` — real
      run against a verified live patch (RA=30.0, Dec=10.0, 2026-08-21..23) inserted 8 rows;
      re-run confirmed idempotent (0 new rows, `UNIQUE(irsa_frame_url)` + `INSERT OR IGNORE`).
- [x] Retry/backoff (`transient_finder/retry.py`, hand-rolled, no new dependency) wraps every
      ALeRCE/IRSA call.
- [x] `scripts/download_pending.py` — downloaded all 8 real FITS frames to
      `config.storage.raw_data_root`; verified one with `astropy.io.fits` (real WCS header,
      3072×3080 float32 science data, not corrupt); `jobs.status` correctly flipped to
      `downloaded`.
- [x] Test infrastructure established this phase (pytest, `pytest.ini` with an opt-in `live`
      marker — `pytest -m live` for real-network tests, excluded by default): 9 unit tests
      (`tests/unit/`, no network) + 3 live tests (`tests/live/`, real ALeRCE/IRSA calls) all
      passing. This pattern is now the template for Phase 2 onward — see testing note below.

## Phase 2 — Classical detection pipeline — DONE (2026-10-30)

- [x] SExtractor wrapped as a subprocess call (`transient_finder/detection/sextractor.py`) with a
      vendored, locked-down config (`config/sextractor/transient.sex` + `transient.param`, plus
      SExtractor's own `default.conv`/`default.nnw`) — per-frame GAIN/SATUR_LEVEL/MAG_ZEROPOINT/
      SEEING_FWHM passed as CLI overrides from each real FITS header, not hardcoded. Catalog
      parsed via `astropy.io.ascii.read(..., format="sextractor")` (confirmed reader), not a
      hand-rolled parser.
- [x] HOTPANTS wrapped (`transient_finder/detection/hotpants.py`) — science vs. reference
      template → difference image, gain/readnoise/saturation again read from real headers per
      side. Reference-template build (`transient_finder/detection/reference_template.py`):
      `reproject.reproject_interp` (now proven on real TPV-distorted WCS, not just the synthetic
      TAN WCS in `experiments/reproject_test/`) + `numpy.nanmedian`, aligned onto the *science*
      frame's own WCS grid (template moves, not the science frame).
      **Documented simplification**: with only 3 same-band frames available (Phase 1's test
      patch), the template per science frame is leave-one-out from the *other 2* frames —
      median-of-2 is really just an average, not robust to cosmic rays. Revisit with a real
      best-seeing-N selection once more frames/nights exist (Phase 8).
- [x] SExtractor re-run on the difference image → `candidates` SQLite table
      (`transient_finder/db.py` `CANDIDATES_SCHEMA`), orchestrated by `scripts/process_band.py`.
      **Real run result** (patch `test-patch-1`, band zr, 3 real frames): all 3 processed without
      error, 3795/6132/13978 raw candidates respectively. Candidate positions cluster correctly
      at RA≈30.2-30.26°/Dec≈10.34-10.35° (matches the real header CRVAL) — mechanics are correct.
      **The high counts are expected, not a bug**: `DETECT_THRESH=1.5σ` on an imperfectly
      PSF-matched, median-of-2-template difference image surfaces mostly subtraction residuals
      around real stars, not genuine transients. Phase 2's job is the *raw* candidate catalog;
      Phase 4 (digest2) and Phase 5 (CNN real/bogus) are the actual filters, not this step —
      don't mistake a high raw count here for a broken pipeline.
- [ ] `joblib.Parallel`/`ProcessPoolExecutor` wrapper over the per-frame work — deferred until
      correctness is confirmed on at least one full night of real multi-band data; 3 frames ran
      sequentially in well under a minute, no parallelism needed yet.

## Phase 3 — Cross-night linking (find-asteroids) — DONE (2026-10-30); its open gap closed by amendment A5/A6

- [x] **Mandatory pre-flight sizing check built into the code path**, not a manual step:
      `transient_finder/linking/find_asteroids_client.py`'s `estimate_hough_bytes()` (the exact
      logic from `experiments/find_asteroids_test/size_check.py`, now real code) is called
      *inside* `link_tracklets()` and raises `MemoryError` before `find_asteroids.search()` is
      ever invoked if the estimate exceeds `config.find_asteroids.max_estimated_ram_gb`.
      **Proven on real data, not just synthetic**: a real run against the actual (noisy, 897-row)
      Phase 2 candidates with a wide velocity/angle window was correctly refused at an estimated
      **42,248,515 GiB** (full-circle angle request) and again at **1,071 GiB** (a narrower but
      still too-wide window) — both refused *before* `search()` ran. A properly narrowed window
      (v 0–0.05 deg/day, angle 0–60°, dx=5″) completed for real, found 9 low-confidence tracklets.
- [x] Tiling implemented (`transient_finder/linking/tiling.py`, `tile_patch()`) — generic
      covering-grid utility; the real test patch (300″ radius) passes through as a single tile
      since it's already small, but multi-tile splitting is unit-tested for when a larger patch
      is used (Phase 8).
- [x] **Real find-asteroids library quirk discovered and fixed while building this** (not in the
      original research): requesting a literal full-circle angle range `[0, 360]` deg silently
      collapses to **zero search directions** — `SearchDirections` normalizes angles into
      `[-180, 180)` via modulo, so `0` and `360` map to the *same* normalized value, producing a
      zero-width window instead of "the whole circle." Confirmed live
      (`directions.b.shape == (0, 2)`), which would have made `link_tracklets` silently return no
      tracklets with no error — worse than a crash. Fixed with `_normalize_angle_range()`:
      clamps any `>=360deg` span to `359.9deg` so `SearchDirections`' own wraparound branch
      handles it correctly. Unit-tested
      (`tests/unit/test_find_asteroids_client_angle_fix.py`).
- [x] **Real gap found and fixed: `jobs`/`candidates` only stored a date-truncated `night`
      string, not a precise observation time** — insufficient for velocity fitting. Added
      `obsmjd` to both tables (`ALTER TABLE ... ADD COLUMN`, idempotent migration in
      `db.init_schema`), backfilled the 8 existing job rows from their real FITS headers'
      `OBSMJD` keyword (`scripts/backfill_obsmjd.py`), and `seed_jobs.py` now populates it going
      forward from IRSA's `obsjd` column.
- [x] **Real-data footnote on `ra_0`/`dec_0` (the regression's raw time=0 intercept)**: with real
      absolute MJD time values (~61273, not small toy numbers like the synthetic test's 0/1/2),
      extrapolating the fitted line back to time=0 (~167 years before the data) produces huge,
      non-physical-looking RA/Dec values (e.g. -2486, -3050) in the real run above. **This is
      expected, not a bug** — `ra_ref`/`dec_ref` (evaluated at the actual `reference_epoch`
      within the data's real time span) are the meaningful position estimates, and those came out
      correctly clustered near 30.0/10.0 in the real run. Don't mistake a weird `ra_0`/`dec_0` for
      broken code; check `ra_ref`/`dec_ref` instead.
- [x] **Real-NEO validation gap partially closed (2026-10-30)** — see
      `docs/validation/2024_yr4_ground_truth.json` and the dedicated section below. Phase 2's
      classical detection pipeline found a real candidate 4.80″ from the known real position of
      asteroid **(2024 YR4)** with a magnitude within 0.26 mag of its MPC-recorded value — a
      genuine (if imperfect) real-world detection, not just synthetic validation. **Still open:**
      running this same real data through Phase 3 (cross-night linking) and Phase 4 (digest2
      scoring) to validate those stages against this same real object — only the Phase 2
      detection step has been checked against real ground truth so far.
      *(Closed by amendment A5/A6: YR4 has only one ZTF frame (V10), so the linking and digest2
      validation moved to (3200) Phaethon (D8): a tracklet on all 7 nights, one 6-night arc,
      digest2 NEO score 100.)*

## Real-NEO validation dataset — (2024 YR4), acquired and initially checked (2026-10-30)

Both Phase 3 and Phase 4 flagged the same gap: no validation against a real, documented moving
object, only synthetic ground truth. Closed partially by acquiring real data for a real case.

**Real case identified via MPC's Observations API** (`data.minorplanetcenter.net/api/get-obs`,
confirmed as a `GET` with a JSON body — an initial `POST` attempt returned 405), not guessed:
asteroid **(2024 YR4)** — the NEO that drew significant public attention in late 2024/early 2025
for a temporarily elevated (later ruled out) Earth-impact probability. Its full MPC observation
record contains **exactly two** real ZTF (`I41`) astrometric observations, both 2024-12-27,
~30s apart, i-band, mag 16.87 (full OBS80 lines and converted RA/Dec/MJD in
`docs/validation/2024_yr4_ground_truth.json`). Confirmed live against IRSA that a real science
frame exists within half a second of the first observation's timestamp, same band — and that the
same fixed survey pointing (field 415/ccd16/qid1) has **13 real frames total** across
2024-12-20 through 2025-01-04 (zg/zr/zi), downloaded into patch `yr4-2024-validation` using the
*existing* `seed_jobs.py`/`download_pending.py` from Phase 1 — no new ingestion code needed.

**Real result**: ran the existing `process_band.py --patch-id yr4-2024-validation --filtercode
zi` (3 real frames) unchanged. The nearest real candidate on 2024-12-27 to the known ground-truth
position is **4.80″ away** (next-nearest real candidate is ~50″ away — not a close competitor),
with `mag_auto=16.61` vs. the MPC-recorded 16.87 (0.26 mag agreement). **Caveat, reported
honestly rather than overclaimed**: the matched candidate's shape metrics
(`FWHM_IMAGE≈11px≈11″`, `CLASS_STAR=0.01`) look non-stellar/extended, not like a clean point
source — consistent with the already-documented Phase 2 simplification (leave-one-out
median-of-2 reference template, imperfect PSF-matching in HOTPANTS with so few reference frames),
not evidence the position/magnitude match is a coincidence. Position match this precise plus
magnitude agreement this close is strong evidence of a genuine detection; the shape-quality issue
is a known imaging-pipeline limitation to improve, not a reason to doubt the match. Reusable
check tool: `scripts/check_ground_truth.py --patch-id --filtercode --night --ra --dec
--radius-arcsec`.

**Not yet done**: validating Phase 3 (linking) or Phase 4 (scoring) against this same real
object — would need the zr/zg frames on additional real nights linked together, which this
dataset's real IRSA coverage could support but hasn't been attempted yet.

## Phase 4 — digest2 scoring — DONE (2026-10-30), with one gap flagged open

- [x] Candidate → `Observation` mapping (`transient_finder/scoring/digest2_client.py`
      `build_observations()`) — mjd/ra/dec/mag/obscode="I41", with the SExtractor
      undefined-magnitude sentinel (99.0) correctly mapped to digest2's own sentinel (0.0).
      **Two real digest2 quirks found and fixed while wiring this to real data** (neither
      documented anywhere, both would have silently produced wrong/missing results):
      1. `classify_tracklet` **requires strictly ascending time order** and fails with a
         generic, unhelpful `"Invalid input (need >=2 obs with motion and time span)"` on
         unsorted/descending input — confirmed live: a real tracklet with genuine ~0.04 deg/day
         motion failed purely because SQL `WHERE id IN (...)` doesn't guarantee row order, and
         reversing the same (working) observation list reproduced the identical failure.
         `build_observations()` now sorts by `obsmjd` ascending unconditionally.
      2. A tracklet containing two candidates from the *same* exposure epoch (duplicate `obsmjd`,
         different positions — a real artifact of linking noisy Phase 2/3 data) is physically
         invalid for a single moving object; handled by the per-tracklet try/except below rather
         than crashing the batch (`score_tracklets()` returns `(result, error)` pairs).
- [x] NEO-score threshold: adopted MPC's own historical NEOCP posting threshold, **`noid.NEO >=
      65`**, from published literature (arXiv:1904.09188; a 2017 Subaru paper citing the same
      figure) — not guessed, same "adopt existing-system precedent" pattern as Phase 3's
      cross-reference radii. Config value (`digest2.neo_score_threshold`), flagged in both config
      and docs as having reportedly drifted over time — a starting point to revisit, not gospel.
- [x] **Real run against the actual 9 Phase 3 tracklets**: all 9 scored successfully (0 failed)
      after the two fixes above. 7 of 9 flagged `worth_review` (NEO≥65) — but **7 of 9 also have
      `top_class="Int"` at NEO=100**, which is itself a meaningful signal: "Int" (hyperbolic/
      unbound-orbit class) saturating at 100 is consistent with motion that's geometrically
      inconsistent with *any* bound solar-system orbit — exactly what you'd expect from
      noise-driven/spurious tracklets (per Phase 2/3's documented candidate-quality caveats), not
      evidence of 7 real NEO discoveries. Don't mistake a high `worth_review` count here for
      "found real asteroids" — it's the expected shape of running this stage on noise.
- [ ] **Still open, not silently closed: empirical threshold validation against real labeled
      tracklets.** Same honest gap as Phase 3 — this test patch has no documented real NEO, so
      there's no ground truth to calibrate the 65 threshold against for *our* actual
      candidate/tracklet quality. Needs the same future step flagged in Phase 3 (a documented
      historical NEO apparition with available ZTF/IRSA coverage).

## Phase 5 — CNN classifier (braai, primary) — DONE (2026-10-30), fine-tuning deferred to Phase 7

- [x] Cutout extraction (`transient_finder/classification/cutouts.py`): science/template/
      difference 63×63×3 triplet per candidate. **Exact preprocessing confirmed by reading the
      actual Duev et al. 2019 paper text (`pdftotext` on the arXiv PDF), not a notebook guess**:
      channel order (science, template, diff), each channel **independently** L2-normalized,
      edge cutouts padded with a constant `1e-9` (not zero).
- [x] braai loaded via the confirmed recipe inside a long-lived process, batch inference
      (`model.predict(..., batch_size=256)`) — model files moved from `experiments/braai_test/`
      to their permanent home `models/braai/` (same reasoning as Phase 0's HOTPANTS move).
- [x] **Real gap found and fixed**: `candidates` had `diff_image_path` but no
      `science_image_path`/`template_image_path` — the template file was only reconstructable by
      filename convention. Added both columns, updated `process_band.py` to persist them, and
      re-ran it (already idempotent) to backfill the real candidate rows.
- [x] **Real validation run — the actual point of this phase.** Scored all real candidates in
      both `yr4-2024-validation/zi` (12,500) and `test-patch-1/zr` (23,905):
      - `test-patch-1/zr` (known noise-dominated per Phase 2/4): braai correctly flags the vast
        majority bogus — only 6, 11, and 6 candidates per job (out of 3795/6132/13978) scored
        ≥0.5, mean scores 0.001-0.002. Matches expectation.
      - `yr4-2024-validation/zi`, **the real asteroid candidate (2024 YR4, 4.80″ from ground
        truth)**: braai scored it **0.0001 — essentially "bogus."** Honest finding, not spun as
        success: this is consistent with (not contradicting) the already-documented non-stellar
        shape (`FWHM≈11px`, `CLASS_STAR=0.01`) on that same candidate — braai is correctly
        reflecting that our current difference-imaging quality (leave-one-out median-of-2
        reference template, too few frames for a clean PSF match) doesn't yet produce a cutout
        that looks like braai's training distribution of genuine detections. **This is a real
        finding about this pipeline's current image-quality bottleneck, not a failure of braai
        or of this validation effort.** Improving the reference-template quality (more frames per
        band, Phase 8 scale-out) is now identified as a concrete prerequisite for braai's scores
        to be trustworthy on this pipeline's actual output.
- [x] ~~Bootstrap-via-heuristics TODO~~ **superseded, closed**: braai is immediately usable
      pretrained, so the heuristic-pass fallback (meant only for "if no model exists") isn't needed.
- [x] Fine-tuning loop + wiring Streamlit approve/reject to labels — **done later in amendment
      H3/H4** (automatic labels + dashboard review queue; braai fine-tuned v1 evaluated and
      **not deployed** by the pre-set rule, `models/braai_ft/v1/metrics.json`).
- [x] `tensorflow-metal` installed + benchmarked vs. CPU — 2.3× GPU speedup, but CPU alone
      (~8,800 cutouts/sec) is already far beyond any realistic nightly volume for braai's small
      model. GPU is nice-to-have, not a bottleneck risk, for this specific model.

## Phase 6 — Cross-referencing against known catalogs — DONE (2026-10-30)

- [x] SkyBoT cone search (`transient_finder/crossref/skybot_client.py`) via
      `astroquery.imcce.Skybot`. **Real finding that changed the design**: a strict 3″ search
      radius found *nothing* for the real 2024 YR4 ground-truth position/epoch — widened to
      300″, found it, `centerdist=254.9″`. Investigated rather than just widening blindly:
      independently re-verified our own ground truth via `digest2`'s own `parse_mpc80` (exact
      match), ruled out observer-location/parallax (geocenter vs. Palomar differ by only ~0.4″),
      scanned a ±30 min time-offset grid (best achievable `centerdist` still ~189″, not zero —
      rules out a timescale bug). Conclusion: a **real ephemeris/orbit-fit residual** during this
      object's extremely close/fast approach (`geodist=0.0185 AU`, `RA_rate=-865″/hr`) — small
      orbital uncertainty amplified by the close-approach geometry, not a bug. **Design fix**:
      split the SkyBoT *search* radius (wide, 300″ — config `skybot_search_radius_arcsec`) from
      the *match* radius (strict 3″ convention, config `skybot_match_radius_arcsec`, used only
      for `match_status`). A new `match_status='known_asteroid_distant'` value records "SkyBoT
      found a real named object, just beyond the strict convention" honestly, rather than
      forcing a pass or silently missing the object.
- [x] **Real bug found and fixed via actual execution**: running `cross_reference.py` with a
      subset of `--catalogs` (e.g. `tle` alone) unconditionally overwrote the OTHER catalogs'
      previously-recorded columns back to `NULL` — confirmed live (a real `skybot_match="2024
      YR4"` got wiped by a `tle`-only run). Fixed by initializing each row's working values from
      its *existing* DB columns, not blank, before applying this run's catalog checks.
- [x] **Real reliability issue found and fixed**: `astroquery.imcce`'s default `conf.timeout` is
      **300 seconds**; combined with our own retry wrapper (3 attempts), one slow real SkyBoT
      response could stall a batch run for ~15 minutes on a single candidate — confirmed live
      (a real batch run showed zero progress and near-zero CPU time for 10+ minutes). Capped to
      30s in `skybot_client.py`. Not an astroquery bug, but unacceptable for unattended runs.
- [x] Gaia DR3 cone search (`transient_finder/crossref/gaia_client.py`). Real measured latency:
      ~21s/candidate for its synchronous TAP query (vs. ~2.7s/candidate for SkyBoT) — this and
      the SkyBoT finding together mean **unbounded cross-referencing over thousands of real
      candidates is impractical without batching/parallelization**, flagged as a genuine Phase 8
      scale concern (not solved here), not a reason to skip real validation now.
- [x] Skyfield + CelesTrak TLE propagation (`transient_finder/crossref/tle_client.py`). The
      2-hour refresh/403-ban constraint is a **structural code gate**, not just documented: reuses
      skyfield's own `Loader` file-cache mechanism, checking the cached file's real mtime before
      ever allowing `reload=True`. Real run: downloaded 15,900 active satellites once, confirmed
      via a real test that the strict TLE match radius correctly matched "RAVAN" within 10′ of
      the 2024 YR4 candidate's position (a real but coincidental proximity — correctly
      deprioritized behind the asteroid match by `match_status`'s priority order).
      Palomar Observatory's real geodetic position (lat=33.35619°, lon=-116.86464°,
      elevation=1675.18m — cross-checked against USGS GPS station PMOB, Wikipedia, and Caltech's
      own operational reference) is used as both the SkyBoT `location` and the TLE observer site.
- [x] "Unmatched" threshold/logic decided (research doc §5a), adopted from existing-system
      precedent rather than guessed: SkyBoT 3″ match / 300″ search (see real finding above),
      Gaia DR3 3″ (ZTF's own published alert-stream convention), CelesTrak TLE 10′ (conservative
      ceiling over published LEO TLE propagation error). All config values
      (`config/project_config.yaml` `cross_reference.*`), not hardcoded constants.
- [x] **Real validation — the actual point of this phase**: the known real 2024 YR4 candidate
      (id 96696) correctly resolves to `match_status='known_asteroid_distant'` with
      `skybot_match='2024 YR4'`, `skybot_sep_arcsec=253.1`. A real 10-candidate batch from the
      same patch surfaced 3 more real matches to a *different* known asteroid, **"2017 FB32"**
      (separations 40.9″-220.9″) — this ZTF field genuinely had multiple real minor planets
      passing through during the survey window, not just the one we specifically targeted. 7/10
      correctly came back `unmatched` (expected, these are noise candidates).

## Phase 7 — Dashboard & daemon — dashboard DONE (2026-10-30), launchd explicitly deferred

- [x] SQLite concurrency pattern decided and verified: WAL mode + `synchronous=NORMAL` +
      default 5s busy timeout, both daemon and dashboard allowed to write — zero errors under
      a real concurrent read/write test. Apply these PRAGMAs on every connection.
- [x] Streamlit app (`dashboard/app.py`): progress view (real counts from jobs/candidates/
      tracklets/tracklet_scores) + candidate gallery (default-sorted by `rb_score DESC`,
      reusing the real `transient_finder.classification.cutouts.extract_cutout` — not
      reimplemented display logic) + Approve/Reject buttons writing `candidates.label`/
      `labeled_at` — this *is* Phase 5's labeling mechanism, per the original design. All real
      SQL queries validated directly against the real database before asking the user to launch
      the server (see `dashboard/display.py` for the display-only normalization helper, unit
      tested separately — a real bug was found and fixed here: the all-NaN fallback path left
      `lo` as NaN while only fixing `hi`, causing an invalid-cast warning, caught by its own unit
      test).
      **Verified for real with the user's own running server**, not just "the code looks
      right": navigated the actual dashboard (Playwright), confirmed the Progress tab's real
      counts match the database exactly, opened the `yr4-2024-validation` candidate gallery
      (real cutout images rendering, ranked by `rb_score` as designed), clicked Approve on one
      real candidate and Reject on another, and confirmed both `label`/`labeled_at` writes
      actually persisted in SQLite (`90245→approved`, `86586→rejected`) and the UI reflected the
      update after its rerun. **Real consequence of the ranking design, not a bug**: the known
      2024 YR4 candidate (id 96696, `rb_score=0.0001`) sorts to the very bottom of 12,500
      candidates and isn't reachable via pagination in the UI as built — the gallery is
      deliberately rb_score-ranked, not a general lookup-by-id tool; a direct-id search would be
      a reasonable future addition, not attempted here. *(Later done: amendment A8.4, candidate
      lookup by id.)*
- [x] **Tracklet Progression tab added** (2026-10-30, user-requested): shows a tracklet's
      candidates in chronological order (not `rb_score`-ranked like Candidate Review) — a
      "blink" strip of diff-image cutouts across nights, each labeled with the exact real
      capture date/time (`Time(obsmjd, format="mjd").iso`, not just the `night` date), plus a
      full science/template/diff detail view per night below. Reuses the same real
      `extract_cutout`/`normalize_for_display` functions — no new image logic.
      **Building this surfaced a real, significant data-integrity bug**: `tracklets.
      candidate_ids` are plain integer references to `candidates.id`, but
      `scripts/process_band.py`'s idempotent re-run pattern (`DELETE` + re-`INSERT`) issues
      *new* AUTOINCREMENT ids on every reprocessing — silently orphaning any `tracklets`/
      `tracklet_scores` rows created *before* that band was last reprocessed. Confirmed live:
      the original 9 `test-patch-1/zr` tracklets (linked in Phase 3, before that band's Phase 5
      backfill reprocessing) had **0 of their referenced candidate ids still existing** — the
      Tracklet Progression view surfaced this immediately as empty results. Checked the full
      database: 9 of 42 tracklets were affected (only `test-patch-1/zr`'s original batch; every
      other band's tracklets were created *after* their last reprocessing, so unaffected).
      **Fixed** by deleting the 9 stale tracklet/tracklet_score rows and re-running the already-
      proven `link_tracklets.py`+`score_tracklets.py` for that band — reproducible derived data,
      not a loss. Verified 0/42 tracklets have dangling candidate ids afterward.
      **Not fixed at the root cause** — flagged as risk #16: any future reprocessing of a band
      after its tracklets have been linked will reproduce this same silent orphaning. A stable
      natural key (e.g. `(job_id, x_image, y_image)`) instead of the surrogate autoincrement id,
      or a referential-integrity check in `process_band.py` before it deletes candidates with
      downstream references, would close this properly — not attempted here. *(Root cause
      closed the same day by amendment A1: `downstream_references()` guard in
      `scripts/process_band.py` + `tracklet_members` join table with foreign keys. See risk #16.)*
      **Verified visually with the real running server**: Playwright screenshot confirms real
      diff-image cutouts actually render (not just that DOM elements exist) with correct real
      timestamps (`2026-08-21 09:43:29 UTC`, etc.) in chronological order.
      **Three user-driven refinements, each verified against real data and the live UI:**
      1. *Wide field, fixed sky center* — the progression strip now uses the real **science**
         image (diff removes static stars, defeating the purpose) at 301px, centered on the
         tracklet's fixed `ra_ref`/`dec_ref` via each night's own WCS, so stars stay put and a
         real mover visibly shifts.
      2. *Dark background* — two real display bugs fixed in `dashboard/display.py`: (a) edge
         padding (up to ~28% of a wide cutout near the CCD edge) was dragging the percentile
         stretch's low anchor to ~0, washing sky out to ~227/255; (b) even with padding excluded,
         a symmetric 1–99 percentile stretch puts background mid-range by construction. Replaced
         with a sigma-clipped stretch (median−0.5σ → median+5σ): background ~23/255, stars white.
         My first fix only addressed (a); the user correctly pointed out it still looked washed
         out — summary stats (median 97/255) had looked "fine" to me, but the rendered image
         didn't. Lesson recorded: inspect the actual rendered output, not just a statistic.
      3. *Red circle on the candidate* — marks each night's *own* detected position
         (`cutout_local_position()` mirrors `extract_cutout`'s exact indexing), not the fixed
         center. Verified on tracklet 11: marker moves (151,152)→(148,149)→(34,84)→(37,87) px.
      The view is immediately diagnostic: for near-zero-velocity tracklet 10 the circle sits on
      the same static star every night — visibly not a mover, consistent with its noise-driven
      digest2 `top_class=Int`. Unit tests added for padding exclusion, dark-background rendering;
      `pillow==13.0.0` added to `requirements.txt` as a now-direct dependency.
- [ ] `launchd` plist for the daemon — **deferred again, explicitly, by the user's own
      instruction this session ("test completely... then install the cron (launchd) later")**,
      consistent with the original 2026-10-30 decision to prove on-demand operation first.
      Nothing new attempted here; test plist + heartbeat script remain prepared in
      `experiments/launchd_test/` for whenever that phase starts.
- [x] Disk-space/retention policy: **pre-flight free-space guard now wired into code**
      (`transient_finder/storage.py` `check_free_space()`, called from
      `scripts/download_pending.py` before any download) — not just a config value anymore.
      **Retention/cleanup mechanism built** (`transient_finder/retention.py`
      `find_expired_files()`/`cleanup()`), dry-run by default, unit-tested against synthetic temp
      files — **deliberately NOT run against the real `raw_data_root` this session**: nothing
      there is close to 30 days old (everything downloaded today), and it holds real validation
      data (the 2024 YR4 dataset) this project spent real effort acquiring. Built and tested;
      not yet exercised for real, by design.

## Phase 8 — Scale out (more patches / nights) — DONE (2026-10-30)

Ran the full pipeline on the real, previously-downloaded-but-unprocessed bands: `test-patch-1`
zi (3 frames) + zg (2 frames), `yr4-2024-validation` zr (5 frames) + zg (5 frames) — the first
time any band has had a 4-frame reference template (vs. the 1-2-frame leave-one-out used
everywhere so far).

- [x] **Real finding, reported honestly rather than forcing the expected narrative**: the
      hypothesis that more reference frames → cleaner subtraction → fewer spurious candidates
      did **not** clearly hold. Average candidates/frame: `test-patch-1/zg` (1 ref frame) =
      1559.5 — the *lowest* of all six bands processed to date; `yr4-2024-validation/zg`+`/zr`
      (4 ref frames) = 5436.4 / 5094.6 — *higher* than `yr4-2024-validation/zi` (2 ref frames) =
      4166.7. Reference-frame count is not the dominant factor in candidate-count variation;
      per-field/per-night conditions (seeing, background, bright/saturated source density) look
      more influential. Noted as a real finding to revisit with more controlled data later, not
      papered over.
- [x] **The literal Phase 8 TODO — re-running the Phase 3 memory pre-flight gate at larger real
      scope — actually caught something real.** The exact velocity/angle window already proven
      safe on the 3-day-baseline bands (v 0–0.05 deg/day, angle 0–60°, dx=5″) was **correctly
      refused** by the pre-flight gate on `yr4-2024-validation`'s 5-frame bands (real time
      baseline ~15 days, not ~2–3): estimated 218.7 GiB (zr) and 53.7 GiB (zg), both far over the
      2 GB budget — the longer real time baseline inflates the spatial-extent term the gate is
      specifically designed to catch. A correctly-narrowed window (v 0–0.005 deg/day) completed
      for real on both bands. This is exactly the gate doing its job at a new real scale, not a
      close call.
- [x] Scoring (digest2) and classification (braai) both ran to completion on every newly-linked/
      detected real band with zero failures — `test-patch-1` zi/zg and `yr4-2024-validation`
      zr/zg all scored and classified without error, consistent with every stage holding up as
      real data volume grows.
- [x] Cross-referencing (SkyBoT/Gaia) run on a small real sample (`--limit 8`) per newly-
      processed band, consistent with Phase 6's already-measured latency constraints (risk #13) —
      exhaustive cross-referencing at full volume remains the documented Phase 8+ concern, not
      attempted here. **Real finding, flagged as risk #15**: of 43 real candidates checked across
      Phase 6+8 (mostly known noise), 28 (65%) came back `known_asteroid_distant`, surfacing 13
      distinct real catalogued asteroids (2015 HB64, 2013 HS163, 1990 RN8, 2000 QV255, 1999 WT1,
      2008 WT22, 2008 EW47, 2016 YP25, 2017 FM17, 2019 VC20, 1992 RP3, plus 2017 FB32 and
      2024 YR4 from Phase 6). The wide 300″ search radius needed to catch real close-approach
      ephemeris residuals has weak discriminative power in this ecliptic-adjacent field — most
      random points land near *some* real catalogued body. `known_asteroid_distant` is a weak
      heuristic, not a strong identification, until a velocity-consistency check is added.
- [ ] Revisit Dask / cloud-burst GPU only if real bottlenecks appear at this stage (per research
      doc §4 — deliberately not built in from day one). Not needed yet: every real run this
      session completed in well under a minute per stage.

---

## Risks & mitigations

Ranked roughly by how much damage an unmitigated version could do.

| # | Risk | Where it bites | Mitigation |
|---|------|----------------|-------------|
| 1 | ~~find-asteroids memory blowup~~ — **RESOLVED (2026-10-30)**: `estimate_hough_bytes()` gates every `link_tracklets()` call, proven on real data — correctly refused two real oversized windows (42M GiB, then 1,071 GiB) before `search()` ran, before a properly-narrowed window completed for real. | Phase 3, any real run | Gate is structural (in the function itself, not a wrapper script). Tiling available for larger patches. Keep using the gate for every new parameter combination — it already caught two real would-be blowups during this phase's own verification. |
| 2 | ~~SQLite concurrent write/read corruption or lock contention~~ — **RESOLVED (2026-10-30)**: WAL mode + `synchronous=NORMAL` + default busy timeout tested under real concurrent load, zero errors. | Phase 7 onward | Apply the tested PRAGMAs on every connection; no further action needed unless write volume changes drastically from what was tested. |
| 3 | **CONFIRMED (2026-10-30), not just theoretical**: neither braai nor MeerCRAB was trained on our actual patch/depth/cadence — real run proved it: braai scored the real known 2024 YR4 detection at 0.0001 ("bogus"), because our current difference-imaging quality (too few reference frames) doesn't match braai's training distribution. | Phase 5 | Mandatory local fine-tuning loop fed by the dashboard's own approve/reject actions (Phase 7) before trusting thresholds operationally — now backed by concrete evidence of why, not just a precaution. Improving reference-template quality (more frames/band, Phase 8) is a concrete prerequisite identified from this real result. |
| 4 | ~~HOTPANTS build is fragile~~ — **RESOLVED (2026-10-30)**: patches committed as `tools/hotpants/apple-silicon.patch` + README with from-clean-clone build steps. A future macOS/Xcode version could still surface new portability issues, but re-applying the known fix is now mechanical. | Phase 0/2 | No further action unless a *new* build error appears; if so, add it to the same patch file. |
| 5 | **External API dependency** (ALeRCE/IRSA/Lasair/CelesTrak/SkyBoT/Gaia) — any of these can go down, rate-limit, or change schema without warning, and the daemon runs unattended overnight. | Phases 1, 6 | Retry/backoff on all external calls; CelesTrak's documented 2h-refresh/403-ban rule must be hard-enforced in code, not just remembered; fallback chain already designed for ZTF data source (ALeRCE → IRSA → Lasair). |
| 6 | **MeerCRAB weight license ambiguity** beyond personal use — unresolved, not researchable further (needs an email to the authors). | Phase 5, only if MeerCRAB is ever used beyond personal/exploratory use | Mitigated by design: braai (clean MIT) is the primary model; MeerCRAB is a documented fallback only. If MeerCRAB usage ever expands, that email is a hard prerequisite, not optional. |
| 7 | ~~find-asteroids and braai have only been validated on synthetic ground truth~~ — **braai now RESOLVED (2026-10-30)**: run against the real 2024 YR4 candidate, see risk #3 — real result obtained (score 0.0001), not a success but a real, actionable finding. **find-asteroids (Phase 3) still NOT run against this real object** — only its synthetic recovery test and a run on noisy real data (no known object) exist so far. | Phase 3 | Run Phase 3 linking against the `yr4-2024-validation` patch's multi-night data before trusting it operationally — this dataset has real multi-night/multi-band coverage that could support this. |
| 8 | ~~Disk space growth~~ — **RESOLVED (2026-10-30)**: raw data moved to external storage (927GB free), 30-day retention policy set in `config/project_config.yaml`. Still open: the actual cleanup job and free-space pre-flight guard are config values, not yet wired to running code. | Phase 7, ongoing operation | Implement the cleanup job + pre-flight guard against `config.storage.*` before any multi-night unattended run. |
| 9 | ~~Dependency drift~~ — **RESOLVED (2026-10-30)**: `requirements.txt` created at project root, pinning every verified direct dependency including the load-bearing TF/tf-keras pin. | All phases, long-term | Re-verify `tensorflow-metal` compatibility explicitly before ever bumping tensorflow/tf-keras versions in this file. |
| 10 | **launchd daemon behavior is assumed, not tested** — crash-restart, logging, and failure visibility are all unverified. | Phase 7 | Deliberately kill the daemon process during setup and confirm launchd actually restarts it, before relying on "it'll just work" for unattended overnight runs. **Deferred by design** (user decision 2026-10-30): manual/on-demand runs come first; this risk only becomes live once the always-on daemon phase actually starts. |
| 11 | **Pinned dependency versions can silently become incompatible with each other** — already happened once: an unpinned TensorFlow install resolved to 2.21.0, which silently broke `tensorflow-metal` (import-time crash, not a warning). | Phase 0, ongoing | Hard-pin `tensorflow==2.19.1` + `tf-keras==2.19.0` specifically (not "latest") in `requirements.txt`; re-verify `tensorflow-metal` compatibility explicitly before ever bumping either package. |
| 12 | **SWarp has no Homebrew formula** — would have been a second from-source build risk like HOTPANTS. | Phase 2 (reference template step) | **Resolved**: use `reproject` (pip, prebuilt wheel, zero build risk) for alignment + `numpy.median()` for the stack — verified working, no SWarp dependency needed at all. |
| 13 | **Cross-reference (SkyBoT/Gaia) latency makes unbounded real runs impractical** — measured ~2.7s/candidate (SkyBoT) and ~21s/candidate (Gaia synchronous TAP query); a 300s default astroquery timeout combined with our retry wrapper could also stall a run for ~15 min on one slow response (hit this live during Phase 6). | Phase 6, any real run at scale | Timeout capped to 30s in `skybot_client.py` (resolved). Batching/parallelization or an async query path for full-patch runs is a genuine Phase 8 scale concern, not yet solved — don't run `cross_reference.py` unbounded over thousands of real candidates without `--limit`/`--candidate-ids`. |
| 14 | **CONFIRMED real (2026-10-30), not hypothetical: the find-asteroids memory pre-flight gate's "safe" window is scope-dependent, not universal.** A velocity/angle window proven safe on a 3-day real time baseline was refused at 218.7 GiB when re-run on the same patch's 5-frame/~15-day-baseline bands (Phase 8). | Phase 8, any wider real time baseline or patch | **This is the gate working as designed**, not a new risk — but it confirms a previously-"safe" CLI invocation must always be re-checked (not reused blindly) whenever the real time baseline or candidate volume changes, even for the same patch. Never copy a previously-safe `link_tracklets.py` command to a new real scope without letting the gate re-evaluate it. |
| 15 | **CONFIRMED real (2026-10-30): `known_asteroid_distant` has weak discriminative power in asteroid-dense (ecliptic-adjacent) fields at the wide 300″ search radius.** Across 43 real candidates cross-referenced in Phase 6/8 (mostly known noise/artifacts, not real objects), **28 (65%)** came back `known_asteroid_distant`, surfacing 13 *different* real catalogued asteroids. The 300″ net needed to catch genuine close-approach ephemeris residuals (risk already noted in Phase 6 re: 2024 YR4) is wide enough that, near the ecliptic, most random points land near *some* real catalogued body regardless of whether the candidate itself is real. | Phase 6 onward, any ecliptic-adjacent field | Not resolved — flagged honestly, not papered over. `known_asteroid_distant` should be treated as a weak heuristic, not a strong identification, until combined with a velocity-consistency check (does the candidate's own multi-night motion trend match the matched object's predicted motion, not just a single-epoch proximity snapshot) — not yet built. |
| 16 | **RESOLVED (2026-10-30, amendment A1)**: `process_band.py` refuses `--reprocess` while labels, tracklets or cross-references depend on a job (`downstream_references()`), and `tracklet_members` replaced the JSON `candidate_ids` with foreign keys. Original finding kept below. **CONFIRMED real (2026-10-30): `tracklets.candidate_ids` references break silently if `process_band.py` ever reprocesses a band after its tracklets were already linked.** `process_band.py`'s idempotent re-run pattern issues fresh AUTOINCREMENT `candidates.id` values on every re-run; any `tracklets`/`tracklet_scores` row created before that still points at the old, now-deleted ids. Found by building the Tracklet Progression dashboard feature: 9 of 42 real tracklets had 0 of their referenced candidate ids still existing. | Any phase after Phase 3, whenever a band is reprocessed post-linking | Fixed *this instance* by deleting the 9 stale rows and re-running `link_tracklets.py`+`score_tracklets.py` (reproducible derived data, not a loss) — verified 0/42 dangling afterward. **Root cause not fixed**: a stable natural key (e.g. `(job_id, x_image, y_image)`) instead of the surrogate id, or a referential-integrity guard in `process_band.py`, would close this properly. Until then, re-running `link_tracklets.py`/`score_tracklets.py` after any `process_band.py` re-run on the same band is required, not optional. |
