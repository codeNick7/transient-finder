# Raspberry Pi 4B / Arduino UNO Q deployment feasibility (2026-11-04)

Decision direction from this session: run the full pipeline on the Pi 4B (single node,
easiest to deploy/configure); treat the UNO Q as an optional CNN-inference offload
experiment, not a required architecture element. This doc records the pro/con analysis and
the per-dependency ARM/Linux porting check behind that call. Nothing here has been run on
real Pi/UNO Q hardware yet — everything below is either confirmed via package-index/distro
research, or explicitly flagged as unverified and requiring the real board.

## UNO Q as a CNN-inference offload node — pros/cons

The CNN step is `braai`, a 312K-parameter Keras/TensorFlow real/bogus classifier. Phase 5
research (2026-10-30) already measured that CPU-only inference on a laptop is "far faster
than any realistic nightly volume needs" — GPU (tensorflow-metal) only gave ~2.3x on top of
an already-fast baseline. That measurement is the load-bearing fact for this analysis.

**Pros of offloading inference to the UNO Q:**
- Isolates the one "exotic" dependency stack (tensorflow/tf-keras/h5py, with its history of
  real breakage — the tensorflow-metal ABI break and the legacy-HDF5-loader issue both hit
  this project already) onto a single service, limiting blast radius if it breaks again.
- Puts otherwise-idle hardware to some use.
- Clean service boundary (HTTP/socket in, score out) if you want to experiment with it later
  without coupling the main pipeline to it.

**Cons:**
- No throughput problem exists to solve. Given the 312K-param model and the existing CPU
  timing data, offloading buys ~0 latency/throughput benefit.
- Adds a second OS image, a second dependency stack to track, and a network boundary — pure
  overhead relative to the point above.
- Creates a new availability dependency: every classification now depends on the UNO Q being
  up and reachable. A hung/offline UNO Q would stall work that would otherwise run fine
  standalone on the Pi.
- UNO Q's Linux side (Qualcomm QRB2210, 4×Cortex-A53 up to 2.0GHz, 2–4GB RAM, Adreno 702 GPU)
  has no confirmed TensorFlow GPU/NPU acceleration path — inference there would also be
  CPU-only, on weaker cores than the Pi's Cortex-A72. It could plausibly be *slower* than just
  running braai on the Pi directly.
- Full TensorFlow is heavy for a 2–4GB board; a real deployment would want TFLite conversion
  (quantized), which means re-validating the real/bogus scores after conversion — this
  pipeline's scores are already known to be sensitive to subtle preprocessing details (channel
  order, per-channel L2-norm, `1e-9` edge padding instead of zero); a TFLite conversion is
  exactly the kind of step that could silently perturb scores the way the legacy HDF5 loader
  issue did.

**Recommendation:** build and validate the full pipeline standalone on the Pi 4B first. If the
UNO Q offload is pursued later, treat it as additive and fail-soft (Pi falls back to local
inference if the UNO Q is unreachable), never a single point of failure for the pipeline.

## Per-dependency ARM/Linux (Raspberry Pi OS, 64-bit, aarch64) porting check

Current `requirements.txt` is explicitly pinned for "Apple Silicon macOS, Python 3.12" — none
of these pins should be assumed to carry over; each needs independent re-verification on the
Pi, not a copy-paste. Confidence levels below reflect what's been checked via package-index/
distro research in this session, not actual installation on hardware.

**Low risk — mainstream aarch64 Linux wheels exist, pure-Python or long-established:**
`tf-keras`, `h5py`, `reproject`, `scikit-image`, `alerce`, `requests`, `PyYAML`, `astroquery`,
`skyfield`, `streamlit`, `streamlit-autorefresh`, `pillow`, `scikit-learn`, `joblib`, `lxml`.

**Checked and confirmed via search, with a hard gating requirement:**
- `numba==0.68.1` + `llvmlite==0.50.0` — recent llvmlite ships official manylinux aarch64
  wheels, and Numba's own release notes explicitly call out aarch64/Raspberry Pi wheel
  availability (since ~0.54). **Gate: this only works on 64-bit Raspberry Pi OS (aarch64).**
  32-bit Raspberry Pi OS (armv7l) is NOT supported by current llvmlite — confirm the Pi is
  running the 64-bit OS image before anything else.
- `tensorflow==2.19.1` — official TensorFlow PyPI wheels have shipped aarch64 Linux builds
  since ~2.9 per community sources; reasonably confident this resolves without a source build
  on a 64-bit Pi OS + Python 3.12, but the exact 2.19.1/cp312/aarch64 combination wasn't
  directly confirmed on PyPI's file list — verify with a real `pip install` before relying on
  it. Drop `tensorflow-metal==1.2.0` entirely from the Pi requirements file — it's Apple-only.

**Unconfirmed — real risk of a source build or failure, flagged explicitly rather than
assumed either way:**
- `digest2==2.8.2` — PyPI lists wheels "for common platforms" but aarch64 Linux coverage
  wasn't confirmed; may fall back to compiling its CPython C extension from source (needs a C
  compiler, which `apt install build-essential` covers — low difficulty, just unconfirmed
  whether it's even necessary).
- `astroscrappy==1.3.0` — a Cython/C extension. Conda-forge publishes linux-aarch64 builds,
  but PyPI wheel coverage for aarch64 wasn't confirmed (pip wheels and conda builds are
  separate). May need a source build (needs numpy headers + gcc — standard, just unconfirmed).
- `find-asteroids==0.1.3` — thin PyPI metadata; source is `stevenstetzler/find-asteroids` on
  GitHub. Didn't confirm from search whether it's pure-Python+numba (which would inherit the
  numba/llvmlite aarch64 support above) or has its own compiled component — needs reading the
  actual package source before relying on it.
- `mcd-regression==0.1.1` — a `find-asteroids` dependency, small/niche; unconfirmed but low
  stakes given its size (easy to vendor or patch if it fails to install).

**Action before relying on any of the three "unconfirmed" packages above:** run
`pip download <pkg>==<version> --only-binary=:all: --platform manylinux2014_aarch64 --python-version 3.12`
(or the real 64-bit Pi OS's actual glibc-tagged platform) to get a definitive yes/no on wheel
availability, rather than discovering it mid-deployment.

## External C/Fortran tools (not pip-installed)

- **SExtractor**: better news on Linux than macOS. Debian/Ubuntu ship it as the
  `source-extractor` package (with `sextractor` kept as a transitional alias), confirmed via
  the Debian and Ubuntu package pages. Raspberry Pi OS is Debian-based, so
  `sudo apt install source-extractor` should work directly — no from-source build needed at
  all, unlike the Homebrew-formula gap on macOS. Still worth confirming the exact version
  Raspberry Pi OS's repos carry (Debian stable ships 2.25.0+ds-3; the project's existing config
  may assume behavior from whatever version macOS's `brew` provided).
- **HOTPANTS**: no apt/distro package exists (same gap as the missing Homebrew formula on
  macOS) — must build from source again. One genuine improvement: Linux has a native
  `malloc.h` (glibc), so the macOS-specific `malloc.h`→`stdlib.h` patch across 6 files becomes
  unnecessary. **Unconfirmed and not assumable either way:** whether Raspberry Pi OS's default
  GCC is as strict by default as the macOS Clang toolchain that required relaxing
  `-pedantic-errors` to `-Wno-error=strict-prototypes` — this needs a real build attempt on the
  actual board; don't assume it either builds clean or needs the same patch.
- **find_asteroids memory pre-flight gate** (`estimate_hough_bytes()`): becomes *more* load-
  bearing on the Pi, not less. The project already had one real OOM kill from this exact code
  path during research on a dev laptop with far more RAM headroom than a Pi 4B's 4–8GB. The
  RAM cap in `config/project_config.yaml` (`find_asteroids` section) must be re-tuned down to
  the Pi's real free-memory ceiling, not inherited unexamined from whatever value was tuned for
  the laptop.

## Ingestion (Phase 1)

Lowest-risk piece to port — pure network I/O (ALeRCE cone search, IRSA FITS download) plus
light JSON/FITS parsing via mainstream packages (`alerce`, `requests`, `astropy.io.fits`).
Two Pi-specific things worth a direct check once hardware is available, not assumed:
1. Network reliability/retry behavior over the Pi's actual network link (Wi-Fi vs. wired
   Ethernet) for a 24/7 unattended job — the project's existing `retry.py` pattern should
   cover transient failures, but hasn't been exercised against Pi-specific network flakiness.
2. Sustained write throughput for repeated 40–80MB FITS frames to the external USB
   SSD/SD card — Pi 4B's USB3 ports materially outperform USB2 for this; worth a real
   sequential-write benchmark on the specific drive once chosen (see storage note below:
   recommend a USB SSD over the spare SD card for 24/7 write endurance).

## requirements.txt approach

Recommend a **separate `requirements-linux-aarch64.txt`** (or a `requirements/` directory split
by platform) rather than overwriting the existing macOS-pinned file — same philosophy as the
existing inline comment flagging `tensorflow-metal` as mac-only, just formalized per-platform.
Every pin in it needs independent re-verification by actually installing on the Pi, not
copied from the macOS file's version numbers assuming they'll resolve the same way on a
different OS/architecture.

## What remains genuinely unverifiable without the physical Pi/UNO Q hardware

- Whether Raspberry Pi OS's default GCC needs the same `-pedantic-errors` relaxation for
  HOTPANTS that macOS Clang needed.
- Real aarch64 wheel availability for `digest2` and `astroscrappy` (needs a live `pip download`
  check, not inference from search results).
- Whether `find-asteroids` has any compiled component beyond numba-JIT'd Python.
- Real sustained write throughput of the specific USB SSD/SD card against the Pi 4B's USB
  ports.
- The Pi 4B's actual free-RAM ceiling for the `find_asteroids` Hough-voting pre-flight gate,
  under real OS/background-process memory pressure, not assumed from the laptop's figure.
- Thermal throttling behavior under sustained multi-hour classical-pipeline runs without an
  active-cooling case.

These are the concrete next checks once the Pi hardware is in hand — not optional,
per the project's standing "verify, don't assume" pattern (see
[[feedback-resource-sizing-before-run]] and [[feedback-verify-library-edge-cases]] in memory).
