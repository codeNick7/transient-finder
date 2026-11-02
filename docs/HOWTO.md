# How to install, run and use Transient Finder

This guide takes a fresh machine to a processed campaign and the review dashboard. Every
command is run from the repository root. Examples use the fish shell; bash/zsh are identical
except where noted.

Tested on macOS 15+ / Apple Silicon with Python 3.12 (48 GB RAM; 16 GB is enough). Linux
works for everything except the Apple-only `tensorflow-metal` pin (remove that line).

---

## 1. Prerequisites

| what | why | install |
|---|---|---|
| Python 3.12 | pipeline + dashboard | `brew install python@3.12` / your distro |
| SExtractor (`sex` on PATH) | source detection on difference images | `brew install sextractor` / `apt install source-extractor` (then `ln -s $(which source-extractor) ~/bin/sex`) |
| cfitsio + a C compiler | building HOTPANTS | `brew install cfitsio` / `apt install libcfitsio-dev build-essential` |
| HOTPANTS | image subtraction | built in step 2 |
| ~150 MB disk per ZTF frame | raw science/mask/difference images | an external disk is fine |
| Space-Track account (free, optional) | naming satellite streaks | https://www.space-track.org |

No account is needed for IRSA (ZTF images), MPC, JPL, SkyBoT, Gaia, ALeRCE, BTS or TNS.

## 2. Install

```fish
git clone https://github.com/codeNick7/transient-finder.git
cd transient-finder
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt

# HOTPANTS (not on Homebrew): see tools/hotpants-build/README.md
git clone https://github.com/acbecker/hotpants.git tools/hotpants
cd tools/hotpants
git checkout 63e126081509a52e96260acdcf2f77b31096c173
git apply ../hotpants-build/apple-silicon.patch      # macOS only
make
cd ../..
tools/hotpants/hotpants | head -3                     # prints its usage
```

One-time data for digest2 (the MPC's observatory codes, ~200 KB, cached inside the package; the
pipeline also fetches it on first use, but the offline test suite expects it to be there):

```fish
.venv/bin/python -c "from digest2.model import ensure_obscodes; print(ensure_obscodes())"
```

Check the install with the offline test suite (about 2 minutes; no network):

```fish
.venv/bin/python -m pytest -q
```

## 3. Configure

All settings are in `config/project_config.yaml`. Each threshold there has a comment giving its
source, either ZTF's published value or a measurement in `docs/validation/`. Machine-specific
values go in **`config/local.yaml`** (git-ignored). It is merged over the default config:

```yaml
# config/local.yaml
storage:
  raw_data_root: /Volumes/BigDisk/transient-finder-raw    # where frames are written (default ./raw)
```

Optional: a Space-Track login for satellite identification goes in `.env.local`. This file is
git-ignored, and the values are never printed or logged.

```
SPACETRACKUSER=you@example.org
SPACETRACKPASS=your-password
```

For a throwaway setup (tests, experiments), point every script at another config with
`TRANSIENT_FINDER_CONFIG=/path/to/config.yaml`. That config is then used exactly as written.

## 4. Run a campaign

A **campaign** is a sky region plus a UTC window `[D1, D2)`. The reference images must end
before D1, and catalogues are evaluated at each frame's mid-exposure. Scripts check these rules
and refuse to break them.

```fish
# 1. find the ZTF frames (IRSA) and queue them
.venv/bin/python scripts/seed_jobs.py --campaign my-field \
    --ra 328.02 --dec 1.58 --radius-arcsec 300 --start 2021-01-04T00:00 --end 2021-01-18T00:00

# 2. run every stage: resumable, idempotent, one run per campaign at a time
.venv/bin/python scripts/run_pipeline.py --campaign my-field

# useful variants
.venv/bin/python scripts/run_pipeline.py --campaign my-field --from filter        # resume from a stage
.venv/bin/python scripts/run_pipeline.py --campaign my-field --only link          # one stage
.venv/bin/python scripts/run_pipeline.py --campaign my-field --soak               # twice; 2nd must change nothing
.venv/bin/python scripts/run_pipeline.py --campaign my-field --mpc-truth docs/validation/x.json   # target's MPC astrometry
```

To follow a **moving object**, seed one small cone per night along its path. Use `--within` to
restrict each cone to that night:

```fish
.venv/bin/python scripts/seed_jobs.py --campaign my-neo --ra 316.57 --dec -3.158 --radius-arcsec 60 \
    --start 2021-01-04T00:00 --end 2021-01-18T00:00 --within 2021-01-04T00:00 2021-01-05T00:00
```

Progress is logged to `logs/<campaign>.log` and recorded in the `runs` table, which the dashboard's
Progress tab shows. If a stage fails, the run stops at that stage. Re-running resumes from it.

### Stages

`download → detect → classify → streaks → stars → filter → trails → link → skybot → crossref →
identify → label → audit` (see the README for what each one does). `identify` needs the
Space-Track login. Without it, streaks are still detected and removed, but not named.

## 5. Review in the dashboard

```fish
.venv/bin/streamlit run dashboard/app.py
```

Choose a campaign in the sidebar, then:

- **Progress**: frames, candidates, cross-match results, tracklets, streaks, stage runs.
- **Movers**: within-night tracklets show a fixed-sky strip with a blink GIF. Cross-night arcs
  are listed with their digest2 NEO score.
- **Stationary transients**: detections that recur at one position with no star there.
- **Satellites**: the detected streak and the identified satellite's predicted track. Confirm or
  relabel it.
- **Review queue / Candidates**: approve or reject. Your labels are kept apart from the automatic
  labels and can be used to fine-tune braai (`scripts/finetune_braai.py`).
- **Re-validation**: the 40 published objects (section 6), covering all campaigns.

## 6. Re-validate against published objects

This re-runs the case study in the README from scratch:

```fish
.venv/bin/python scripts/select_revalidation_targets.py   # 20 NEOs (SBDB + MPC) + 20 SNe (BTS + TNS) -> docs/validation/revalidation/
.venv/bin/python scripts/seed_revalidation.py             # one campaign per object, up to 3 nights
.venv/bin/python scripts/run_revalidation_campaigns.py    # download all, then every stage per campaign (resumable)
.venv/bin/python scripts/revalidate.py                    # tiers + checks -> results.json/.csv + the dashboard tab
```

`run_revalidation_campaigns.py` skips the `identify` stage, which names satellites with
Space-Track (each new night needs its own element-set history, and Space-Track allows fewer than
300 requests an hour). Streaks are still detected and removed. Add `--with-identify` to name them.

Published records (MPC observations, TNS pages) are cached under `<raw_data_root>/published_cache`.
Delete that folder to query the services again.

## 7. Tests

```fish
.venv/bin/python -m pytest -q                                   # offline suite (default)
.venv/bin/python -m pytest -q -m live                           # opt-in: real services, rate-limited, slow
.venv/bin/python -m pytest -q --cov=transient_finder --cov=dashboard
```

## 8. Troubleshooting

| symptom | cause / fix |
|---|---|
| `hotpants binary not found` | build it (step 2). The path must be `tools/hotpants/hotpants`. |
| `sex: command not found` | install SExtractor. On Debian/Ubuntu the binary is called `source-extractor`; link it as `sex`. |
| `PermissionError` under `/Volumes/...` or `only N GB free ... refusing to proceed` | the raw-data disk is not mounted or is full (`storage.min_free_space_gb`). The pipeline never falls back to another disk. |
| a stage fails | read `logs/<campaign>.log`, fix the cause, re-run (it resumes). |
| `campaign already running (pid N)` | another run holds `logs/locks/<campaign>.lock`. A lock whose pid has exited is taken over automatically. |
| TNS HTTP 429 | the public pages allow 10 requests per 60 s. The client waits 7 s between requests and caches each page. |
| first Gaia query takes ~40 s | `astroquery.gaia` contacts the archive when imported, so it is imported only when needed. |

## 9. Data and privacy

`data/` (the SQLite DB), `raw/`, `logs/`, `.env*` and `config/local.yaml` are git-ignored. Raw
frames are public ZTF data from IRSA. Delete them with the retention policy
(`storage.retention_days`, `transient_finder/retention.py`); files referenced by labelled
candidates are kept.
