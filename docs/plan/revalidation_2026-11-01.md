# Plan 2026-11-01 — Re-validation of 40 published transients, public repo, README case study

User request (2026-11-01), decisions taken by the user the same day:
- Top-40 list = **20 recent NEOs + 20 supernovae** (published records).
- Depth = **up to 3 nights per object**.
- README "AI" case study = **pipeline ML only** (braai CNN, fine-tuned braai v1, calibrated
  filters, tracklet-level ML tier) with with/without comparisons — no claims about dev tooling.
- Repo = code + tests + config + docs + README figures + `models/` + small CSV/JSON summaries;
  no DB, raw frames or caches; never `.env.local`. **MIT license**.
- Remote: `https://github.com/codeNick7/transient-finder.git` — user pushes; we only commit
  (after validation).

Hard fact measured 2026-11-01: IRSA public ZTF science frames end ~**2026-09-01** (4 test
cones, latest obsdate 2026-08-30 … 2026-09-01). The objects must have published records from
before that date.

## R. Re-validation of 40 published objects

### R1. Selecting the 40 (truthful, reproducible, recorded)
- [x] R1.1 NEOs: choose NEOs with **MPC-accepted ZTF (obscode I41) astrometry** in
      2026-06-01 … 2026-09-01. This guarantees public ZTF frames contain the object, and the MPC
      I41 positions are per-exposure ground truth (same approach as Phaethon, A5). Candidate
      pool from JPL SBDB query API (NEOs observed in that window); per-object observations from
      the MPC Observations API. Rank = number of I41 nights (≥2 preferred so cross-night
      linking can be tested), then brightness; take the top 20. Store selection + reasons
      in `docs/validation/revalidation/neo_selection.json` (with query URLs and the
      retrieval time).
- [x] R1.2 SNe: choose from the **ZTF Bright Transient Survey** public catalogue (spectroscopically
      classified, peak mag ≤ 18.5): the 20 brightest SNe with peak in 2026-06-01 … 2026-08-25.
      Record ZTF name, TNS name, class, redshift, peak mag and date, position.
      `docs/validation/revalidation/sn_selection.json`.
- [x] R1.3 Verify each published record by an independent second source where possible
      (NEO: JPL SBDB orbit class; SN: TNS public object page / ALeRCE), and record any
      disagreements rather than hiding them.

### R2. Running the workflow per object
- [x] R2.1 `scripts/seed_revalidation.py`: one campaign per object (`reval-neo-<desig>`,
      `reval-sn-<name>`), up to 3 nights. NEO: one 60" cone per I41 exposure position
      (as Phaethon). SN: one 60" cone at the published position, nights chosen around the
      peak (one before, at, after peak where ZTF has frames). Uses `seed_jobs` logic (window,
      mid-exposure rule, quality flags) — no copy of it.
- [x] R2.2 Resource sizing before running (feedback rule): count frames from the IRSA metadata,
      measure free disk on the raw volume, estimate GB and hours; report before the bulk run.
- [x] R2.3 Run `scripts/run_pipeline.py` per campaign (all 13 stages). Stationary transients:
      confirm what the linker/crossref do with a stationary, recurring unmatched source
      (columns `stationary`, `match_status`) before scoring — investigate, do not assume.

### R3. Confidence score (rule-based, every component shown)
- [x] R3.1 `transient_finder/evaluation/revalidation.py`:
  - NEO components: fraction of MPC I41 exposures recovered (≤3"), median astrometric offset
    vs MPC, passed H1 filters, in an intra-night tracklet, cross-night linked, digest2 NEO
    score, braai tracklet tier, crossref status (SkyBoT match).
  - SN components: fraction of covered epochs detected at the published position (≤2"),
    offset, braai score, passes H1 filters, stationary across nights, not a Gaia star / not a
    known asteroid, our difference magnitude vs the BTS peak magnitude.
  - Tiers (documented, deterministic): **Confirmed** (all key components agree), **Likely**,
    **Weak**, **Not recovered** + **Not observable** (no usable frame) — never merged.
  - A numeric 0–100 score = fraction of applicable checks passed (no hidden weights).
- [x] R3.2 Unit tests for the scoring rules (each tier boundary; not-observable vs not-recovered).
- [x] R3.3 `scripts/revalidate.py` writes `revalidation_results` table +
      `docs/validation/revalidation/results.json` / `.csv`.

### R4. Dashboard tab "Re-validation"
- [x] R4.1 `dashboard/data.py` loader + new tab in `dashboard/app.py`: table of the 40 with tier,
      score, components, published reference (link), our measurement; per-object cutout strip.
- [x] R4.2 AppTest in `tests/dashboard/test_app.py`; visual check on the user's running server.

## G. Public repository
- [x] G1 `.gitignore` (data/, raw/, logs/, .venv, caches, `.env*`, .playwright-mcp, *.fits).
- [x] G2 Scan for secrets and absolute personal paths in tracked files; make paths
      config-driven / relative where they are.
- [x] G3 `LICENSE` (MIT), `requirements*.txt` check, clean-checkout test (fresh venv install +
      test suite) — validates the how-to.
- [x] G4 `git init`, `git remote add origin …`, commit after the full validation. User pushes.

## D. Documentation
- [x] D1 README.md: inner workings (stage-by-stage diagram), the two known-object results
      (Phaethon, 2024 YR4) vs MPC, the 40-object re-validation summary, ML case study.
- [x] D2 `docs/HOWTO.md`: install, configure, seed a campaign, run, dashboard, tests.
- [x] D3 Visual proofs `scripts/make_figures.py` → `docs/images/*.png`, all from the DB /
      validation JSON (no hand-entered numbers): braai ROC vs truth, candidate funnel with and
      without ML/calibrated filters, real-object retention per stage, per-detection vs
      tracklet-level braai, base vs fine-tuned braai, astrometry vs MPC, re-validation tiers.
      Include the cases where ML did NOT help.

## Progress log
- 2026-11-01: plan written; IRSA public-data end date measured.
- 2026-11-01: R1 clients written + checked on real data: `ingestion/mpc_client.py` (OBS80 parser
  reproduces all 36 stored MPC truth observations exactly), `ingestion/published_catalogs.py`
  (SBDB, BTS CSV, TNS page), `ingestion/horizons_client.py`. Findings:
  - only 13 NEOs FIRST observed in 2026 have I41 astrometry in the window -> pool widened to
    NEOs observed in the window (the agreed option said "discovered or observed"); ranking puts
    the most recent discoveries first among equal night counts;
  - BTS 'type' lags TNS in 2026 (4/47) -> type/redshift read from the TNS page; TNS public pages
    are rate limited to 10 per 60 s (x-rate-limit headers) -> 7 s pacing + cache;
  - Horizons returns TLIST rows SORTED BY TIME (not in request order) -> client maps them back;
    provisional designations ('2026 MV1') must not be read as asteroid numbers.
- 2026-11-01: R3 `evaluation/revalidation.py` + 15 unit tests. Checked on the two known objects:
  Phaethon CONFIRMED 100 (34/34, 0.095" to MPC, 0.10" to JPL); 2024 YR4 CONFIRMED 75 - finding:
  its MPC-published ZTF trail ends are 1.17" from the JPL orbit (3-sigma 0.19") while our trail
  centroid is 0.19" from it (cross-track), so NEO astrometry is checked against MPC OR JPL.
  YR4 honestly fails braai (0.0 on a trail) and catalogue identification (SkyBoT ~255" off).
  `truth.mpc_truth` refactored onto `mpc_observation_matches` (Phaethon 34 / YR4 1, unchanged).
- 2026-11-01: G1/G2: `.gitignore`; personal raw-data path moved to git-ignored
  `config/local.yaml` (resolved config byte-identical before/after; test_config.py); hotpants and
  meercrab are separate upstream checkouts -> not vendored (HOWTO builds hotpants).
- 2026-11-01: SN selection done (20 TNS-classified: 13 Ia, 2 Ia-91T, 4 II, 1 IIn; z 0.006-0.07;
  BTS peak 15.6-18.2). Every SN has 3 usable nights at peak. NEO scan: ZTF reports few NEOs to
  the MPC (2 of the first 256 newest have >= 3 I41 nights), so the early stop is unlikely and the
  full ~1,350-object scan runs (~1 h, cached). Scan made exact-early-stoppable anyway.
- 2026-11-01: `identify` skipped for re-validation campaigns (Space-Track: < 300 req/h and each
  history window once; ~100 new nights would need thousands of requests; names unused here) -
  streaks are still detected + filtered. `scripts/run_revalidation_campaigns.py` (--with-identify).
- 2026-11-01: R4 tab + AppTest (mutation: broken image path -> test fails). Mutation checks of the
  tier rules: 6/6 caught. 17 re-validation unit tests (incl. synthetic NEO + JPL rescue).
- 2026-11-01: D3 figures script (`scripts/make_figures.py`, matplotlib pinned in
  requirements-dev.txt); README rewritten (re-validation section pending results); LICENSE (MIT);
  `git init` + remote origin added (nothing committed yet). DB backup `data/backups/transient_finder_pre_reval.db`.
- 2026-11-01/02: user decision: 15 NEOs with ZTF astrometry + 5 NEOs ZTF did not report (truth = JPL
  Horizons at each frame). All 40 seeded and processed (217 frames detected; 3 correct
  no_valid_reference: two HTTP 404, one reference built after D1).
- Failures met and fixed (each with a test): Gaia query hung 4 h on a dead socket -> 120 s socket
  timeout; transient reference-download errors were retiring jobs -> ReferenceDownloadError,
  only HTTP 404 is permanent (old test simulated 404 as OSError - corrected); filter stage held a
  write transaction across L.A.Cosmic/Gaia -> commit early + 60 s busy wait. A duplicate
  downloader (orphaned child after I killed only its parent) caused 65 '.part' races - my error,
  re-downloaded.
- Scoring corrections from the data: a tracklet with ONE real detection is not the object's
  motion (>= 2 own detections and >= half); SN photometry compared in the BTS peak band only.
- RESULT: SNe 20/20 confirmed (129/130 frames, 0.28" median, same-band brightest within
  -0.54..+0.21 mag of BTS peak). NEOs: 15 observable all found at the published position
  (78/82 exposures, 0.30" from JPL) but only 2 with the pipeline's own tracklet/trail -> 6 likely,
  9 weak; 5 not observable (ZTF reports from non-public frames; 310737 public frames 66 s off).
- Findings left for the user: cosmic-ray filter rejects 27/124 real SN detections (fix trades
  ~1,200 more review candidates); linker v_max 2 deg/day excludes 7 fast NEOs; 3-point tracklets
  ambiguous in dense fields (712 on one LJ2 night); 2 visits/night cannot link.
- R4.2 visual check on the user's server: tier bar charts used Streamlit's alphabetical colours
  (misleading) -> per-tier counts; default object = first with frames. Frames + checks render.
- 372 tests pass.
- 2026-11-02: G3 clean-checkout test (staged files exported, fresh venv from requirements*.txt):
  FIRST RUN 7 failed - digest2 only looks for its observatory-codes file and a fresh install has
  none (our venv got it during setup on 2026-10-30). Fixed: digest2_client calls
  ensure_obscodes() (one MPC download, cached) + HOWTO one-time step. Re-run: 372 passed
  (HOTPANTS binary linked from the workspace build; building it is the HOWTO's separate step).
- 2026-11-02: G4 committed locally (user pushes).
- 2026-11-02 USER DECISIONS: keep the cosmic-ray filter as is; keep NEO linker limits (2 deg/day,
  min 3 points/night, greedy); braai v1 stays NOT deployed; satellite identification stays skipped
  for re-validation campaigns. README section 3 updated to record them. Next: review (code ->
  docs -> results), user request.
- 2026-11-02 REVIEW (user: code + docs + results). Fixed: trail motion credit requires an agreeing
  rate (test + mutation); Gaia-galaxy limit of 'not_a_star' documented; seed_revalidation
  --dry-run writes nothing; one metadata_quality_problems() helper (seed_jobs + both re-validation
  scripts; test); docstring; HOWTO identify-skip note; README notes on 2026 NV1 (photometry
  unreliable on both sides) and SN2024aijq (2-year gap); README results table now regenerated
  between markers by revalidate.py. Re-score: tiers unchanged (only rule texts changed). Verified
  all 4 'no public frames' NEOs over ~4 weeks. 375 tests pass.
