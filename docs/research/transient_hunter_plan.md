# Transient Hunter — Research Plan

Goal: detect transients (asteroids, satellites, uncatalogued objects) in public sky-survey imagery,
starting with one small sky patch, scaling to more patches/nights, running continuously in the
background on a laptop with a small review dashboard.

## 1. Data source — VERIFIED

**Start with ZTF (Zwicky Transient Facility), via ALeRCE + direct IRSA access.**
- **ALeRCE** (alerce.readthedocs.io): **no authentication required at all.** Python client:
  `from alerce.core import Alerce; client = Alerce(); client.query_objects(ra=.., dec=.., radius=..,
  survey="ztf")` (radius in arcsec; `survey` param now required, no default). No published rate
  limit found. Lowest-friction starting point — use this first.
- **IRSA archive** (irsa.ipac.caltech.edu/docs/program_interface/ztf_api.html): public science
  images need **no login**; no documented rate limits. Spatial query:
  `.../ibe/search/ztf/products/sci?POS=<ra>,<dec>&ct=csv`; direct FITS download follows
  `.../ibe/data/ztf/products/sci/<yyyy>/<mmdd>/<fracday>/ztf_..._sciimg.fits`; cutouts via
  `?center=RA,DEC&size=50arcsec`. Use this once you need raw FITS for your own difference imaging.
  Open item: exact date-range query syntax and the difference-image (not just science-image) URL
  pattern weren't confirmed — check the ZTF Metadata page when implementing.
- **Lasair** (lasair.readthedocs.io) as fallback/second option: needs free account → API key
  (`Authorization: Token` header). Confirmed rate limit: **100 calls/hour, max 10,000 rows/query**
  on a free token (power users can request 10,000/hr + 1M rows). Cone search:
  `GET https://lasair-ztf.lsst.ac.uk/api/cone/?ra=<deg>&dec=<deg>&radius=<arcsec,max 1000>&requestType=...`
- **Skip ANTARES for now** — requires contacting the team for an institutional API key/secret, not
  self-service.
- Pan-STARRS1 (fully public, no registration) as a static reference/baseline catalog, not for
  live detection.
- Rubin DP1 is public but tiny (7 fields); DP2 (the useful ~59 TB) is restricted to data-rights
  holders — not accessible to us now. Treat as a future upgrade path once/if we get access.

Why ZTF: fully open today (ALeRCE needs zero signup), FITS is a standard format, data volume for
one patch over a few days is laptop-sized (MBs–few GB).

## 2. Detection pipeline (classical, before any ML)

```
raw FITS frames (one patch, N nights)
   -> SExtractor            (per-frame source catalog: position, flux, shape)
   -> HOTPANTS               (difference image: frame vs. stacked reference template)
   -> SExtractor again       (candidate detections on the difference image)
   -> linking across nights  (find-asteroids, or simple velocity-clustering, for tracklets)
   -> digest2                (cheap NEO-likelihood score / first-pass filter)
```
- HOTPANTS: https://github.com/acbecker/hotpants — mature, C, no GPU, runs fine on a laptop.
- find-asteroids: https://github.com/stevenstetzler/find-asteroids — lighter shift-and-stack,
  works on catalogs (not raw pixels), laptop-friendly.
- **digest2 — VERIFIED, use this.** The original `Smithsonian/digest2` repo is deprecated
  (2026-05-01); it now lives in **`Smithsonian/mpc-public`** (official MPC repo, pushed as
  recently as 2026-10-29 — actively maintained). C, fast, no GPU/cluster needed, standard
  NEO-likelihood tracklet scorer.
- Skip for now: LSST Science Pipelines (ap_pipe/ip_diffim — correct but heavy Butler/Conda infra),
  KBMOD (needs CUDA GPU; add later for recovering fainter/slower objects).
- **THOR — VERIFIED, skip it.** github.com/moeyensj/thor is active (last commit 2026-03-04) but
  has no pinnable stable release: the only GitHub Release tag is `v1.0` (2021, marked
  prerelease), the README calls the current `main` (v2.0, a full rewrite) "not guaranteed to be
  stable," and v2.0 is explicitly architected for cloud-scale distribution, not a single laptop.
  No simpler confirmed public "citizen-science" linker was found either (nothing concrete from
  Pan-STARRS MOPS is public) — fall back to `find-asteroids` or hand-rolled velocity-clustering
  for cross-night linking, with digest2 scoring survivors. Revisit THOR once v2.0 ships a tagged
  release.
- **ZOGY — VERIFIED, skip for now.** Canonical impl `pmvreeswijk/ZOGY` (MIT, used by
  MeerLICHT/BlackGEM) needs Singularity + Astrometry.net + SExtractor + SWarp + PSFex + a 72GB
  Gaia DR3 calibration table — production-grade infra, not a laptop drop-in. Lighter alternative
  `dguevel/PyZOGY` (MIT, just numpy/astropy/scipy/sep) still requires you to supply your own PSF
  models per image. Statistically better than HOTPANTS, but not worth the setup cost until
  HOTPANTS residuals become the actual bottleneck on candidate quality.

## 3. AI / classifier stage — VERIFIED

- **Deep-HiTS confirmed: training code only, no weights.** github.com/guille-c/Deep-HiTS ships
  only `Deep-HiTS.py` + architecture code (GPL-3.0); README mentions training checkpoints, not a
  shipped model. Not usable as a drop-in.
- **braai confirmed dead-end.** No public repo/weights anywhere — not GitHub, not Zenodo, not
  HuggingFace (the arXiv page's HuggingFace "resources" tag doesn't resolve to an actual model).
- **MeerCRAB — the one confirmed option with real, downloadable pretrained weights.**
  github.com/Zafiirah13/meercrab (MeerLICHT survey real/bogus CNN). Weights hosted on Mega.nz
  (linked from README — git-lfs was unreliable for them). Input: 30×30 px cutouts, 4-channel
  stack New/Ref/Diff/Scorr, shape `(N, 30, 30, 4)`; four model variants exist for different
  channel subsets (NRDS/NRD/NR/D) — pick the variant matching whatever channels your HOTPANTS
  pipeline can produce. License on the weights themselves is unclear (code snapshot on Zenodo is
  CC-BY-4.0, but that only contains code, not the Mega.nz weights) — fine for personal use, check
  with the authors before anything beyond that. Same cross-instrument transfer risk as any of
  these: expect to fine-tune on your own ZTF cutouts, not use completely as-is.
- O'TRAIN, GOTORB, TransientViT: all claim "code available" in their papers but none confirmed to
  ship pretrained weights — training-code-only, same as Deep-HiTS.
- **Revised plan:** start from **MeerCRAB's pretrained weights** (closer to a real starting point
  than training from scratch) and fine-tune on a locally-collected labeled set, rather than
  starting purely from classical heuristics. Still worth doing a quick heuristic pass (PSF
  roundness, flux ratio) first just to bootstrap that labeled set cheaply.
- **CONFIRMED (2026-10-30): weights obtained, Mega.nz not needed.** Repo is vendored locally at
  `meercrab/` (cloned from github.com/Zafiirah13/meercrab). Root cause of the README's Mega
  fallback: the repo is **missing `.gitattributes`**, so a plain `git clone` + `git lfs pull`
  silently leaves `meerCRAB_model/*.h5` as 134-byte LFS pointer text instead of real weights —
  no error is raised, so a naive clone looks "successful" but gives you a corrupt file. Fix (no
  Mega needed): `git lfs smudge < meerCRAB_model/NET3_threshold_9_NRD.h5 > real.h5`, which
  resolves the pointer by its declared oid regardless of `.gitattributes` and downloads the real
  object — verified SHA256 match (`e1d53d8c21e7...`), 109,237,680 bytes. Done in `meercrab/`
  (pointer file replaced in place with the real weights; that dir will always show as locally
  "modified" vs. the upstream commit — expected, not a problem).
  Only **one** model variant is actually shipped as LFS content in this repo:
  `NET3_threshold_9_NRD` (the 3-channel NRD architecture). NET1/NET2/NET1_32_64/etc. appear in
  code but have no corresponding weight files here.
  Still open: weight license beyond personal use remains unconfirmed (unchanged from before).
- **Anomaly/novelty detection** (for truly uncatalogued objects, not just real/bogus): reuse the
  CNN's penultimate-layer features and run an isolation forest (or small autoencoder) on top —
  cheapest path to "flag anything that doesn't look like a known class," no extra large model
  needed.

### 3a. Model decision, revised — DECIDED (2026-10-30): switch primary classifier to braai

A wider model search (not just re-checking MeerCRAB) turned up **braai**
(github.com/dmitryduev/braai, Duev et al. 2019, MNRAS 489, 3582) — the ZTF team's own native
real/bogus classifier. The earlier plan had marked this a dead-end ("no public repo/weights
anywhere"); that was **wrong** and has been corrected by direct verification:
- Real pretrained weights exist in the repo's `models/` directory (`d6_m7.*`,
  `braai_d6_m9.*` — architecture JSON + weights H5, ~1.2MB), MIT-licensed (confirmed via GitHub
  API `license` field — no Mega.nz, no ambiguity, unlike MeerCRAB).
- **Verified loadable and runs real inference**, end-to-end, in this project. Environment
  snag found and solved: the weights are Keras-2.2.4-era HDF5; TensorFlow 2.21 (the current pip
  release, needed for a working macOS arm64 wheel — see §4 tech stack) ships Keras 3 by default,
  which cannot deserialize that old format directly. Fix: `pip install tf-keras` (the official
  legacy-Keras-2 compat shim) for architecture loading, plus
  `tf_keras.src.saving.legacy.hdf5_format.load_weights_from_hdf5_group()` for the weights
  specifically (plain `model.load_weights()` fails on this old flat HDF5 layout even under
  tf-keras). Confirmed working: `VGG6`, 312,081 params, loaded + ran inference successfully.
- Also re-verified MeerCRAB loads with the same recipe (27,300,354 params, 104MB, NRD 3-channel,
  2-class softmax output) — so both are usable, this isn't a MeerCRAB rejection on technical
  grounds.

**Decision: braai becomes the primary classifier**, for four concrete reasons:
1. **Native fit, not transfer.** braai was trained on ZTF data by the ZTF team and runs
   operationally on ZTF's own alert stream. MeerCRAB was trained on MeerLICHT (different
   telescope, pixel scale, PSF) and was always going to need domain-transfer fine-tuning before
   it was trustworthy on ZTF cutouts (the original plan said as much). braai needs no such leap.
2. **Clean licensing.** MIT on both code and weights, confirmed via GitHub metadata — no
   "ask the authors" dependency like MeerCRAB's still-open Mega.nz weight-license question.
3. **Input format is free.** braai's 63×63×3 (science, template, difference) triplet is the
   *exact* cutout format ZTF alert packets already ship — if the pipeline ever consumes the ZTF
   alert stream (ALeRCE/Lasair, §1) directly instead of only raw FITS, there is no extra
   preprocessing step to build braai's input. MeerCRAB's NRDS/NRD format needs a Scorr
   (optimal-subtraction significance) channel we'd have to compute ourselves, and only the NRD
   (3-channel, no Scorr) weight variant actually ships anyway.
4. **Much cheaper to run.** 312K params / 1.2MB vs. MeerCRAB's 27.3M params / 104MB — matters for
   the "runs continuously on a laptop" constraint (§4), especially when batching thousands of
   cutouts a night.

MeerCRAB is kept as a documented fallback/ensemble option (already vendored at `meercrab/`,
already confirmed loadable) if braai's false-positive/negative rate on our own ZTF cutouts turns
out worse in practice than the paper suggests — but it is no longer the default starting point.
Both models still need the same next step either way: fine-tune/recalibrate on a small
locally-labeled set of real ZTF cutouts before trusting either one's raw output, since neither
was trained on *our* specific patch/cadence/depth. Bootstrap that labeled set from the classical
heuristic pass (PSF roundness, flux ratio) as already planned.

### 3b. Fine-tuning strategy and local ML config

**Labeled-data bootstrap (no extra tooling needed):** the Streamlit dashboard's planned
approve/reject buttons (§6) *are* the labeling tool — every manual review decision a candidate
gets is a training label. Seed the very first batch with the classical heuristic pass (PSF
roundness, flux ratio) so there's something to review before any model exists at all. Expect
heavy class imbalance (real detections are rare vs. subtraction artifacts/cosmic rays/satellite
glints) — use class-weighted loss, not plain accuracy, from the first fine-tune onward.

**Fine-tuning approach (works for either braai or MeerCRAB, braai preferred per §3a):**
- Freeze the early conv layers (generic edge/blob features transfer fine across instruments);
  unfreeze only the last conv block + dense head for the first round of fine-tuning.
- Low learning rate (1e-4 or lower), early stopping on a held-out validation split, since the
  local labeled set will start tiny (tens to low hundreds of examples) and overfits fast.
- braai's small size (312K params) means even a full unfreeze-and-retrain is cheap once there
  are enough local examples (hundreds+) to not immediately overfit — unlike MeerCRAB's 27M
  params, which really does need the freeze-most-layers approach even with more data.
- Re-evaluate real/bogus thresholds empirically against the local validation split rather than
  trusting the original paper's threshold out of the box — our depth/seeing/cadence will differ
  from both ZTF's production alert pipeline (braai) and MeerLICHT (MeerCRAB).

**Local ML environment (confirmed working on this machine, 2026-10-30):**
- TensorFlow has **no Python 3.14 wheels yet** (the main project venv's Python version) — needs
  its own venv on an older interpreter.
- `.venv-ml` created with Homebrew's `python@3.12` (already installed on this Mac) +
  `tensorflow==2.21.0` (first version confirmed to ship a native macOS arm64 wheel for cp312) +
  `tf-keras` (legacy Keras-2 compat shim, required to deserialize both braai's and MeerCRAB's
  2019-era HDF5/JSON model files — modern bundled Keras 3 cannot load them directly).
- Loading recipe for old-format weights: `tf_keras.models.model_from_json()` for the
  architecture, then `tf_keras.src.saving.legacy.hdf5_format.load_weights_from_hdf5_group()` for
  the weights specifically — plain `model.load_weights()` fails on this old flat HDF5 layout
  even inside tf-keras. Verified working for both models in `experiments/braai_test/`.
- Apple Silicon GPU acceleration: TensorFlow uses `tensorflow-metal` for MPS; not yet installed
  or tested — needed before any real fine-tuning run at scale, CPU is fine for the inference-only
  sanity checks done so far.
- Store fine-tuned checkpoints as new files (e.g. `models/braai_ft_v1.weights.h5`), never
  overwrite the vendored upstream originals. Track a simple manifest (training date, example
  count, class balance, validation metrics) per version — a flat JSON file or a `model_versions`
  SQLite table (ties in naturally with §4's SQLite job/candidate store) is enough for v1; no need
  for a full experiment-tracking tool at this scale.

## 4. Compute / pipeline execution on a laptop

- CPU stages (SExtractor, HOTPANTS, preprocessing): `joblib.Parallel(n_jobs=-1)` or
  `concurrent.futures.ProcessPoolExecutor` over the list of frames/patches — simplest, no daemon
  needed.
- Shared state / job queue: **SQLite** (one `jobs` table: patch_id, night, status; one
  `candidates` table: coords, score, cutout path, timestamp). Doubles as the dashboard's backing
  store — no Redis/Celery needed at this scale.
- Continuous background execution: a long-lived daemon process managed by **launchd** (macOS) —
  restarts on crash, no Docker/k8s.
- GPU inference for the CNN: one dedicated long-lived process holding the model resident in
  memory, fed in batches (256–1024) from the SQLite queue — batching is the single biggest
  performance factor; avoid one-by-one inference.
  **Corrected (2026-10-30): this is TensorFlow/Keras, not PyTorch** — braai and MeerCRAB (§3) are
  both Keras/HDF5 models, so the GPU-acceleration path is `tensorflow-metal` (TensorFlow's Apple
  Silicon GPU plugin), not `torch.device("mps")`. `tensorflow-metal` has not been installed/tested
  yet in this project — flagged as a pre-scale-up TODO in §8.
- Reach for Dask only if single-machine I/O/memory becomes a bottleneck; reach for cloud burst
  (Colab/Kaggle free GPU tiers) only if nightly local runtime becomes impractical — neither needed
  to start.

## 4a. digest2 input format — CONFIRMED (2026-10-30)

**No need to hand-write MPC 80-column text at all.** `Smithsonian/mpc-public/digest2` ships a
real `pip install digest2` Python package (C extension under the hood, pre-built wheels for
Linux/macOS/Windows) with a direct object API:

```python
from digest2 import Digest2, Observation

obs = Observation(mjd=<float>, ra=<deg>, dec=<deg>, mag=<float>,
                   band="V", obscode="I41")   # I41 = Palomar Mountain--ZTF, confirmed
                                                 # against MPC's own ObsCodes.html
with Digest2() as d2:
    results = d2.classify_tracklet([obs, obs, ...])   # one tracklet = list of Observations
```

- `Observation` fields (dataclass): `mjd`, `ra` (deg), `dec` (deg), `mag` (0.0 = none),
  `band` (default "V"), `obscode` (MPC 3-char code), `rms_ra`/`rms_dec` (arcsec, 0 = default),
  `spacebased` (bool), `earth_obs` (geocentric XYZ AU, only for spacebased). All of these map
  directly from what our candidate/tracklet table already has (RA/Dec from SExtractor
  astrometry, mag from flux, mjd from frame timestamp, obscode hardcoded to `I41` for all ZTF
  frames) — no MPC 80-column packing/escaping logic needed in our pipeline.
- MPC 80-column and ADES XML parsers (`parse_mpc80`, `parse_ades_xml`, `parse_ades_psv`) exist
  too, only needed if we ever want to round-trip through files for debugging/sharing, not for
  normal pipeline operation.
- `classify_file(filepath)` and `classify(...)` one-shot convenience wrappers also exist, but
  `classify_tracklet(list_of_Observation)` is the one we want for a live in-memory pipeline.
- Runtime data needed: `digest2.model` (or `.model.csv`) + `MPC.config` + observatory codes
  (bundled or auto-downloaded from MPC) — all handled by the package per its README, not
  something we need to source ourselves.
- **Verified by actual execution (2026-10-30), not just docs.** `pip install digest2` into
  `.venv` worked cleanly (v2.8.2). `Digest2()` needs an obscodes file on first use — its own
  `ensure_obscodes()` helper auto-downloads it from `data.minorplanetcenter.net/api/obscodes` and
  caches it inside the installed package's `data/` dir (one-time, then reused). After that, a
  synthetic 3-observation tracklet through `classify_tracklet()` returned real scores
  (`ClassificationResult(raw=Scores(... NEO=99.6%, MC=0.4%, ...), noid=Scores(...), rms=..., ...)`)
  — the pipeline integration path is confirmed working end-to-end on this machine.

## 5. Cross-referencing against known catalogs — VERIFIED

For each surviving candidate (RA, Dec, time):
1. **SkyBoT** cone search (IMCCE) → known asteroid/comet match?
   `astroquery.imcce.Skybot.cone_search(coo, rad, epoch)`
2. **Skyfield + CelesTrak TLEs** → propagate active satellites to that timestamp, check angular
   separation → known satellite match? Confirmed exact API
   (rhodesmill.org/skyfield/earth-satellites.html):
   ```python
   from skyfield.api import EarthSatellite, load, wgs84
   ts = load.timescale()
   sat = EarthSatellite(line1, line2, name, ts)
   observer = wgs84.latlon(lat, lon)
   topo = (sat - observer).at(ts.utc(year, month, day, hour, minute, second))
   ra, dec, distance = topo.radec()
   ```
   `load.tle_file(url)` pulls straight from a CelesTrak URL and caches it.
   **Use CelesTrak, not Space-Track**, as the TLE source: no auth, no account, bulk endpoint
   `https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=json`. Hard constraint:
   **only download once per 2-hour refresh window** — repeat requests before that return HTTP 403,
   and >50 errors in 2 hours gets your IP firewalled. Cache locally; satellite positions don't
   need sub-hourly freshness for this project anyway. Space-Track (free registration, 30 req/min /
   300 req/hr documented limit) is only worth it later for historical TLEs or decay/maneuver data.
3. **Gaia DR3** cone search (`astroquery.gaia`) → non-moving source at that position → known star
   (this doubles as a static-source false-positive filter).
4. No match anywhere → **"unmatched – interesting"**, flagged for human review / the anomaly
   detector from §3.

`astroquery` covers steps 1 and 3 with a consistent API; step 2 uses `skyfield` + CelesTrak as
confirmed above.

### 5a. Cross-reference matching radius — DECIDED (2026-10-30), adopted from existing systems

No single service publishes an official recommended tolerance (checked SkyBoT's own docs and
several published pipelines — Hubble Asteroid Hunter, Kilo-Degree Survey, ssos pipeline, Fink).
Published choices range from 3″ (well-calibrated point-source astrometry) up to 40″ (looser
timing/astrometry), with satellites needing a much wider radius than asteroids/stars because TLE
propagation error is orders of magnitude larger than astrometric error. Rather than pick an
arbitrary number, adopted the figure the *most directly relevant existing system* (ZTF's own alert
pipeline) actually uses:

- **SkyBoT (asteroid/comet match): 3″.** Matches the documented ZTF alert-stream convention
  (Frank Masci's 2018 ZTF status slides: ~172,000 alert packets linked to known Solar System
  objects within a 3″ radius during the early public-alert period) — this is literally the same
  data source (ZTF) and a published, not guessed, figure.
- **Gaia DR3 (static star) match: 3″.** Same astrometric precision regime as the SkyBoT case
  (point-source, well-calibrated ZTF frames), so the same radius applies by the same reasoning —
  no separate justification needed for a second point-source catalog.
- **CelesTrak TLE (satellite) match: 10 arcmin.** A different physical regime — published
  LEO TLE propagation errors run from ~2′ (OneWeb, Starlink under good conditions) up to several
  arcmin or more under bad timing/stale-TLE conditions (Steward Observatory LEO survey; several
  arXiv photometric-trajectory-accuracy papers). 10′ is a conservative ceiling that comfortably
  covers typical measured error without being so wide it starts falsely matching unrelated
  satellites in a crowded LEO field.
- All three thresholds are configuration values (see §8/implementation plan — project config
  file), not hardcoded constants, so they can be tightened/loosened once real local data shows
  how our actual astrometric/timing precision compares to the literature figures used here.

## 6. Dashboard

**SQLite + Streamlit + `streamlit-autorefresh`.**
- Background pipeline writes progress rows and candidate rows (with cutout file paths, not blobs)
  to the same SQLite file used for the job queue.
- Streamlit app opens a read-only connection, auto-refreshes every 10–30s:
  - progress table/bar: patches processed, nights processed, queue depth
  - sortable/filterable gallery (`st.image` grid) of candidates for manual review, with
    approve/reject buttons that write back to SQLite
- No deployment needed — `streamlit run app.py`, localhost only.
- **Open design question, not yet decided:** the daemon (writer) and dashboard (reader) will
  both touch the same SQLite file concurrently. SQLite supports this via WAL mode
  (`PRAGMA journal_mode=WAL`), but we haven't yet decided whether to rely on WAL + short
  transactions or to route all writes through a single daemon connection with reads elsewhere.
  Needs a decision before real concurrent load, not just quoting "SQLite handles this" — flagged
  as a risk in §8.

## 7. Tech stack — consolidated and compatibility-verified (2026-10-30)

A full pass was done to check every tool/library actually works *together* on this specific
machine (Apple Silicon macOS), not just individually — this is where several real gaps were
found and closed.

**Decision: ONE Python 3.12 venv for the entire project**, not split across Python versions.
Originally the project venv was created on whatever `python3` happened to be first on `PATH`
(Homebrew's, which is 3.14) — but TensorFlow has **no Python 3.14 wheels at all** yet (needed for
braai/MeerCRAB, §3), while `digest2`, `find-asteroids`, and everything else install and run fine
on 3.12. Tested explicitly: installed `digest2` + `find-asteroids` (which pulls in `numba`,
`llvmlite`, `scipy`, `scikit-learn` via its `mcd-regression` dependency) into the *same* venv
that already had `tensorflow==2.21.0` + `tf-keras` — `pip check` reports zero conflicts, and all
three tools (digest2 tracklet classification, find-asteroids size-check, braai model load +
inference) were smoke-tested running successfully from that one venv. The project's `.venv` is
now this consolidated Python 3.12 environment (the old 3.14 one was removed).

**External C binaries — both now confirmed building/running natively on Apple Silicon:**
- **SExtractor**: `brew install sextractor` — bottled, zero build-from-source needed, confirmed
  working (`sex --version` → `2.29.0`).
- **HOTPANTS**: no Homebrew formula exists; had to build from source
  (github.com/acbecker/hotpants) and **this surfaced two real portability bugs**, now fixed and
  documented so the build is reproducible:
  1. `malloc.h` (Linux-only header) doesn't exist on macOS — patched 6 source files
     (`main.c`, `functions.c`, `extractkernOnes.c`, `extractkern.c`, `maskim.c`, `alard.c`) to
     `#include <stdlib.h>` instead.
  2. The Makefile's `-pedantic-errors` flag makes modern Apple clang hard-fail on the code's
     handful of old K&R-style no-prototype function declarations (`-Wstrict-prototypes`
     escalated to an error). Fixed by relaxing just that one flag to
     `-Wno-error=strict-prototypes` (keeping `-Wall`/`-std=c99`), rather than patching every old
     declaration's true signature by hand (some weren't verified against their real definitions,
     so guessing prototypes would have been riskier than relaxing the flag).
  Also required pointing `CFITSIOINCDIR`/`LIBDIR` in the Makefile at Homebrew's `cfitsio`
  (`/opt/homebrew/opt/cfitsio/{include,lib}`) instead of the hardcoded relative default path.
  **Confirmed working**: built binary is native `Mach-O 64-bit executable arm64` (not x86 under
  Rosetta), `./hotpants` with no args prints full usage. Build artifacts live in
  `experiments/hotpants_build/hotpants/` for now — needs a permanent home before implementation
  (see §8 TODOs).

**Follow-up pass (2026-10-30, later same day) — all but one of the above now closed:**

- **`tensorflow-metal` — CONFIRMED WORKING, but required a version downgrade.**
  `tensorflow-metal` 1.2.0 (the current release) fails to even import against TensorFlow 2.21.0
  (`dlopen` error, `_pywrap_tensorflow_internal.so` not found) — the Metal plugin's binary ABI
  hasn't caught up with TF 2.20+. Confirmed working range: **TensorFlow 2.19.1 + tf-keras 2.19.0**
  (versions must match — `tf-keras` enforces a `tensorflow` version range matching its own).
  **This changes the pinned stack**: downgrade from TF 2.21.0/tf-keras 2.21.0 to
  **TF 2.19.1 / tf-keras 2.19.0** project-wide. Re-verified the entire stack after downgrading:
  digest2, find-asteroids, and braai (load + inference) all still work correctly; `pip check`
  clean. GPU (`METAL` PluggableDevice) now detected and used.
  **Benchmark** (braai, batch=1024, 63×63×3 cutouts): GPU 0.049 ms/cutout vs. CPU-only
  0.113 ms/cutout — **~2.3× speedup**, but notably **CPU alone is already fast enough** for this
  model (braai is only 312K params) — at ~8,800 cutouts/sec on CPU alone, GPU is a nice-to-have
  for this specific model, not a requirement, for any realistic nightly candidate volume.
- **Reference-template build step — DESIGNED AND VERIFIED, no SWarp needed.**
  The original research doc's pipeline diagram implied a reference template step but never
  specified how to build one. Standard practice (confirmed via literature: WINTER pipeline,
  DECam Deep Drilling, Rubin DP1) is SWarp-based alignment + median-combination of the
  best-seeing frames — but SWarp has **no Homebrew formula** (another from-source build risk,
  like HOTPANTS). Found and verified a zero-build-risk alternative: **`reproject`**
  (astropy-affiliated, `pip install reproject`, prebuilt `cp311-abi3` wheel — works unmodified on
  3.12, no C compilation at all) handles the WCS-based geometric alignment step. Verified with a
  synthetic two-pointing test: a source injected at a fixed sky position, recorded on two
  different pixel grids/pointings, landed within ~1 pixel of its expected position after
  `reproject_interp` onto the reference grid (that residual is normal point-source/interpolation
  rounding, not a WCS bug). Once frames are aligned this way, building the actual reference
  **template is just `numpy.median()` across the aligned stack** — no second C tool needed at
  our single-patch scale (SWarp's extra value is large-mosaic weighting/background-matching,
  which doesn't apply here).
- **SQLite concurrent daemon+dashboard access — CONFIRMED SAFE with WAL mode.**
  Ran a real concurrent test: one process doing 200 sequential inserts (simulating the daemon)
  while a second process did 150 read-then-maybe-update cycles (simulating dashboard
  approve/reject), both against the same SQLite file with `PRAGMA journal_mode=WAL` +
  `PRAGMA synchronous=NORMAL` + Python's default 5s busy timeout. **Zero errors** across all 200
  writes + 150 reads + 47 concurrent updates. Decision: WAL mode is sufficient for this
  project's actual write volume/contention shape — no need for a stricter single-writer
  architecture.
- **`launchd` daemon — deliberately deferred, not a blocker.** User decision (2026-10-30): prove
  the pipeline correctness with manual/on-demand runs first, before installing anything as an
  always-on background daemon. A test plist + heartbeat script are prepared in
  `experiments/launchd_test/` for whenever that phase starts (crash-restart behavior via
  `KeepAlive`/`SuccessfulExit=false` still needs verifying then, but only then).
- The exact version of Python 3.12 pinned here (3.12.13) should still be checked against each
  library's stated support window periodically — nothing failed today, but worth re-confirming
  if any of these libraries are upgraded later (this is exactly the kind of thing that just broke
  with `tensorflow-metal` above).

## End-to-end flow (one patch, a few nights, repeatable)

1. Pull N nights of ZTF frames for one small patch → SQLite job rows (status=pending).
2. Daemon processes jobs: SExtractor → HOTPANTS → SExtractor → candidates written to SQLite.
3. Link candidates across nights into tracklets → digest2 score.
4. Classify survivors: heuristic filters → (later) fine-tuned CNN → anomaly score.
5. Cross-reference each survivor: SkyBoT → Skyfield/TLE → Gaia → label known/unmatched.
6. Unmatched candidates surface in the Streamlit dashboard for review.
7. Repeat for the next sky patch; accumulate labeled examples to improve the CNN over time.

## Remaining open items
- **IRSA ZTF date-range query + diff-image question — CONFIRMED/CLOSED (2026-10-30).**
  (a) Date-range filtering uses the generic `WHERE` param with a SQL-style clause on the
  `obsdate` column, e.g. `WHERE=obsdate>'2020-01-01' and obsdate<'2020-01-05'` — verified with a
  live query against `.../ibe/search/ztf/products/sci`, returned only rows inside the requested
  window. (b) **IRSA's ZTF API has no difference-image product at all** — its docs list exactly
  five product categories (raw, science, calibration, reference, deep-reference), no diff. This
  isn't a gap in our plan: we were never meant to pull diff images from IRSA — HOTPANTS (§2)
  generates the difference image ourselves from science + reference FITS, which is what the
  pipeline already does. Nothing left to check here.
- **MeerCRAB weight license beyond personal use — still genuinely open, not researchable.**
  Confirming this requires directly emailing the MeerCRAB authors (github.com/Zafiirah13); no
  further desk research will resolve it. Action item for the user, not a research task.
- **find-asteroids — CONFIRMED WORKING (2026-10-30), with a critical memory caveat.**
  `pip install find-asteroids` (v0.1.3, MIT, active repo pushed 2026-09-27) installed cleanly
  into `.venv`. Verified end-to-end on a synthetic 3-night, 123-row catalog (one real moving
  object at v=0.05 deg/day, angle=30°, plus field noise): CLI run correctly recovered the exact
  injected velocity vector (`vra=0.0433, vdec=0.025 deg/day` → v=0.05 deg/day @ 30°, exact match)
  and gathered the right 3 points.
  **Critical finding: the algorithm's memory use is `num_directions × num_x_bins × num_y_bins`
  (uint32 array) and is extremely sensitive to parameter choice.** A first attempt with
  reasonable-sounding params (`--dx 1 arcsec`, velocity 0–0.1 deg/day, angle 0–60°, over a ~1°
  field) required a computed **17,124 GiB** array and was OOM-killed by the OS (confirmed via
  exit code 137 from the background task, not the "exit 0" the wrapper initially reported —
  always check the actual subprocess exit code, not just the shell wrapper's).
  **Mandatory pre-flight step for any real run:** compute `num_dir * num_x * num_y * 4 bytes`
  analytically first (script: `experiments/find_asteroids_test/size_check.py`, calls
  `SearchDirections` + `projected_bounds` directly without allocating the real array) and only
  proceed if the result fits comfortably in RAM. The dominant costs are (a) `dx` relative to the
  velocity-range/time-baseline ratio, and (b) the **spatial extent of the catalog** — a search
  must run on a small tile/patch, not a wide field, or the `num_x × num_y` term alone becomes
  intractable regardless of velocity/angle tuning. Narrowing both the search window (use
  expected-NEO-rate priors, not a blind full sweep) and the spatial tile size to just the
  working patch got the real run down to 0.005 GiB and it completed in seconds.
  **Practical implication for the pipeline:** per-patch processing (already in the plan, §1) is
  not just about laptop I/O — it's a hard memory requirement for this linker. Each run must also
  size its own `--dx`/`--velocity`/`--angle` window against the patch's actual spatial extent via
  the pre-flight check, not fixed constants.
- No simpler confirmed public cross-night linker exists beyond `find-asteroids` (now verified
  working above) — no further search needed, this is the v1 choice.
