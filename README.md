# Transient Finder

Finds **moving objects** (near-Earth asteroids, fast trailed NEOs) and **new stationary
transients** (supernovae) in public Zwicky Transient Facility (ZTF) images. It runs on a
laptop. The steps are difference imaging against references taken *before* the search window,
classical artefact filters calibrated on our own data, a real/bogus CNN (braai), linking of
detections within a night and across nights, satellite-streak identification, and cross-matching
with published catalogues. A Streamlit dashboard is used for review.

It is an **exploratory research project**. Every threshold is either ZTF's own published value
or measured on our data (injections or real ground truth). Every claim below is regenerated from
the database by a script in this repository. The failures are reported alongside the successes.

- **Install and use:** [`docs/HOWTO.md`](docs/HOWTO.md)
- **Design decisions, findings and fixes:** [`docs/plan/`](docs/plan/)
- **Raw evidence (JSON):** [`docs/validation/`](docs/validation/)

---

## 1. How it works

```
 IRSA (public ZTF frames)          published catalogues, used only to CHECK the pipeline
        │                          (MPC, JPL Horizons, SkyBoT, Gaia DR3, Space-Track, BTS, TNS)
        ▼
 ┌─────────────┐  ┌──────────────┐  ┌───────────┐  ┌────────────┐  ┌──────────┐
 │ 1 download  │→ │ 2 detect     │→ │ 3 classify│→ │ 4 streaks  │→ │ 5 stars  │
 │ validated   │  │ quality gate │  │ braai CNN │  │ Hough +    │  │ Gaia per │
 │ FITS + mask │  │ ref < D1     │  │ real/bogus│  │ ZTF mask   │  │ quadrant │
 └─────────────┘  │ HOTPANTS     │  └───────────┘  └────────────┘  └──────────┘
                  │ SExtractor   │                                       │
                  └──────────────┘                                       ▼
 ┌─────────────┐  ┌──────────────┐  ┌───────────┐  ┌────────────┐  ┌──────────┐
 │ 13 audit    │← │ 12 labels +  │← │ 10 cross- │← │ 8 link     │← │ 6 filter │
 │ timeline    │  │ review queue │  │ reference │  │ tracklets, │  │ 7 trails │
 │ rules       │  │ 11 identify  │  │ pos + rate│  │ arcs,      │  │ (fast    │
 └─────────────┘  │ satellites   │  │ 9 SkyBoT  │  │ digest2    │  │  movers) │
                  └──────────────┘  └───────────┘  └────────────┘  └──────────┘
                                         │
                                         ▼
                        SQLite DB  →  Streamlit dashboard (7 tabs)
```

| # | stage | what it does | key evidence |
|---|---|---|---|
| 1 | download | IRSA science frame and ZTF mask. Each file is validated as a real 2-D FITS with every required header key. | A3 |
| 2 | detect | ZTF quality flags (`INFOBITS`, seeing ≤ 5″, limiting mag ≥ 17.5); the frame's mid-exposure must fall inside the campaign window; the IRSA reference image must be built from data **before** D1; HOTPANTS subtraction; SExtractor on the difference image. | A4, T |
| 3 | classify | **braai** (Duev et al. 2019; the ZTF production CNN) scores each 63×63 science/reference/difference triplet. | H2, H4 |
| 4 | streaks | Satellite, aircraft and meteor streaks: a Hough transform on the difference image plus ZTF mask bit 0. In an injection test on the same frames ours recovered 56 % of injected streaks (91 % at S/N 3–5 per pixel); STScI `satdet` recovered 0 %. | S0 |
| 5 | stars | One Gaia DR3 query per CCD quadrant, cached; star positions are propagated to each frame's epoch. | H1 |
| 6 | filter | Classical artefact filters, each with an injection-calibrated threshold: bad pixels, S/N, PSF shape, dipoles, L.A.Cosmic cosmic rays, bright-star halos, edges, streak footprints. | H1, H2 |
| 7 | trails | Fast movers leave a trail within one exposure. Fragments are merged; length, angle, rate and stadium photometry are measured. | H5 |
| 8 | link | Within-night tracklets (≥3 detections on a straight line at constant rate), cross-night arcs, the **digest2** NEO score (the MPC's own scorer), and a tracklet-level braai confidence tier. | A6 |
| 9 | skybot | One SkyBoT query per frame lists every known solar-system object on it. | A5 |
| 10 | crossref | `known_asteroid` only when position **and** motion agree; `known_star` (Gaia); `satellite_streak`. | A7 |
| 11 | identify | Streak versus satellite, from Space-Track historical element sets propagated over the exposure. | S |
| 12 | label | Automatic real/bogus/satellite labels, plus a stratified human review queue. | H3 |
| 13 | audit | Every timeline rule re-checked on the stored data. | T |

`scripts/run_pipeline.py` runs these stages in order. It can resume, each stage is idempotent, a
lock allows only one run per campaign, logs rotate, and every stage is recorded in the `runs`
table. A "soak" run executes everything twice and checks that the second pass changes nothing.

**The timeline rule.** A campaign is a sky region plus a UTC window `[D1, D2)`. Reference
images must end before D1. Known-object, star and satellite catalogues are evaluated at each
frame's mid-exposure. Nothing from after a frame can leak into the decision about that frame.

---

## 2. Two known objects, end to end (compared with public records)

| | (3200) Phaethon, 2021-01-04 → 18 | 2024 YR4, 2024-12-27 |
|---|---|---|
| public record | 34 ZTF (I41) positions accepted by the MPC | 2 MPC-accepted ZTF positions (the two ends of one trail) |
| found by the pipeline | **34 / 34** exposures | **1 / 1** exposure, as a 10″ trail |
| position vs MPC | median **0.09″** | 1.03″ (see below) |
| position vs JPL orbit (Horizons) | median **0.10″** | **0.19″** |
| artefact filters | all 34 kept | kept |
| linking | a tracklet on every night (7); one **6-night arc** | a single exposure; motion measured from the trail |
| digest2 NEO score | **100** | n/a (one exposure) |
| trail rate vs MPC | n/a | **1207 vs 1211 ″/h** (0.4 %) |
| trail length vs MPC | n/a | **10.06 vs 10.09″** |
| re-validation tier | **confirmed, 100 / 100** | **confirmed, 75 / 100** |

**A finding about the published record.** For 2024 YR4, the midpoint of the two MPC-published
ZTF trail ends is **1.17″** from JPL's orbit solution, whose 3σ uncertainty there is 0.19″.
Our own trail centroid is **0.19″** from that solution. The offset is almost entirely
across-track (1.00″ across versus 0.24″ along), so it is not a timing convention. The
astrometric check therefore accepts agreement with either the MPC positions or the JPL orbit.

YR4 still fails two checks, honestly: braai scores the trail **0.0** (braai was trained on point
sources), and SkyBoT's position for YR4 is about 255″ off, so the catalogue cross-match cannot
name it. Details: `docs/validation/h2_*.json`, `docs/validation/trail_validation.json`,
`docs/plan/amendment_2026-10-30.md` (A5, H5).

---

## 3. Re-validation: 40 recently published objects

The question here is whether the pipeline, run blind on the public ZTF frames, finds 40
objects that others have published, and how confident its own evidence is. The published record
is used only to say where and when to look. Every decision (filters, braai, linking, digest2,
cross-matching) is the pipeline's own. Each object gets a tier and a score, where the score is
the percentage of applicable checks passed, with no hidden weights. Rules:
`transient_finder/evaluation/revalidation.py`.

**How the 40 were chosen.** The rules are written in `scripts/select_revalidation_targets.py`;
the selections, with their query URLs and retrieval times, are in `docs/validation/revalidation/`.
Public ZTF frames at IRSA ended on 2026-09-01 when this was run (measured), so all objects come
from June to August 2026.

- **20 bright supernovae.** Objects in the ZTF Bright Transient Survey that are spectroscopically
  classified on TNS (an "SN" name), peaking at ≤ 18.5 mag between 2026-06-01 and 08-20; the 20
  brightest. Type and redshift come from each object's TNS page. Each campaign covers up to 3
  nights around the peak.
- **15 recent NEOs with published ZTF astrometry.** NEOs observed in the window (JPL SBDB,
  H ≤ 22) that ZTF itself reported to the MPC (observatory code I41). Ranked by the number of ZTF
  nights, then by most recent discovery. Only 15 of 1,349 such NEOs exist: ZTF reports few NEOs
  to the MPC.
- **5 recent NEOs ZTF did not report.** Chosen by the user's decision to make up 20. These are
  2026 discoveries that JPL's orbit places on public ZTF frames at V ≤ 19.5. The truth here is
  the JPL Horizons position at each frame's mid-exposure. This is the harder test: these are
  objects ZTF's own pipeline never submitted.

![tiers](docs/images/revalidation_tiers.png)

| | supernovae | NEOs |
|---|---|---|
| found at the published position | **129 / 130** frames, all 20 objects | **78 / 82** published exposures, all 15 observable objects |
| position offset (median) | **0.28″** from TNS | **0.30″** from the JPL orbit (0.33″ from the published positions) |
| brightness | our brightest in the peak's band is within −0.54…+0.21 mag of the BTS peak (median −0.12) | median within 0.5 mag of the MPC-reported magnitude for 14 of 15 |
| the pipeline's own evidence of a real object | detected at a fixed position on 2–3 nights, for every object | its own tracklet or trail for **2 of 15** |
| tiers | **20 confirmed** | **6 likely, 9 weak, 5 not observable** |

![astrometry](docs/images/revalidation_astrometry.png)

**What this says, plainly.**

- **Supernovae: re-found every time.** Every object was found in every processed frame but one,
  0.28″ from its published position, and at a fixed position on 2–3 nights. No known star or
  asteroid sits at any of the positions. braai scores 1.0 for 16 of the 20.
- **NEOs: found, but the pipeline's own motion evidence is weak.** All 15 observable NEOs are
  detected where the MPC or JPL says they were (78/82 exposures, 0.30″). But in only 2 cases did
  the pipeline itself build a tracklet or trail from them, so most NEOs are rated "likely" or
  "weak", not "confirmed". The measured reasons:
  1. **Speed limit.** The within-night linker accepts at most 2°/day, a value tuned on Phaethon
     (1.2°/day). Seven of these NEOs move 2.2–7.8°/day: recent discoveries are often close
     approaches.
  2. **Three points in a dense field are ambiguous.** On 2026 LJ2's night (3 frames with
     1,900–3,900 filter-passed detections each), the linker found 712 three-point tracklets.
     The real one (0.25″ rms) lost one of its detections to a chance alignment that fitted
     better (0.16″). Phaethon worked because it had 4–5 frames per night in a sparser field.
  3. **ZTF's cadence.** Many fields get only 2 visits per night, and the linker needs 3.
  4. **braai scores most of these NEOs near 0.** They are faint (V 19–21) and slightly trailed.
     That is the same limitation measured in section 4.
- **Not observable (5).** For four NEOs, ZTF's reports to the MPC come from frames that are not
  in the public archive. IRSA has no public frame at those positions for 2–4 weeks around the
  reports. For the fifth, 310737, public frames exist that night (04:56, 05:02 and 05:32 UTC),
  but ZTF's reports come from four other exposures (04:50, 04:55, 05:21 and 05:26). The nearest
  is 66 s from a public frame, beyond the 60 s same-exposure rule. The object was probably on the
  public frames, but this test scores only against published exposures. "Not observable" is
  reported as such and never counted as a miss.
- **Two records to read with care.** For **2026 NV1**, ZTF's own two published magnitudes
  disagree by 5.9 mag (24.53 and 18.67). Our two matched detections also disagree (21.3 and 16.2)
  and score braai ≈ 0. The positions match (0.41″ and 0.75″), but the photometry is unreliable on
  both sides. **SN2024aijq** was discovered in June 2024 at 19.0 mag. In July 2026 the pipeline
  finds a transient at the same position at 18.3–18.7 mag on 3 nights. A Type II supernova should
  be far fainter two years on, so this is either a late rebrightening or a different event at that
  position. The pipeline confirms the transient; it cannot tell which.
- **SkyBoT names none of the recent NEOs** (`catalog_identified` fails for all of them). Its
  catalogue lags new discoveries, and for 2024 YR4 its position was 255″ off. Published MPC and
  JPL positions are the reference instead.

**Things this run found and fixed** (each with a test; details in `docs/plan/revalidation_2026-11-01.md`):

- **Scoring:** a tracklet holding one real detection plus two unrelated ones was being credited as
  the object's motion. It now needs ≥ 2 of the object's detections, making up at least half its
  members.
- **Gaia hang:** a Gaia query hung for 4 hours on a dead connection after a network drop. Every
  Gaia call now has a 120 s socket timeout and is retried.
- **Reference downloads:** an interrupted download (connection reset, 503) marked frames as
  permanently "no valid reference". Only HTTP 404 is permanent now; anything else is retried.
- **Database locking:** the filter stage held a database write lock through L.A.Cosmic and Gaia
  queries, so a parallel writer failed with "database is locked". It now commits first and waits
  up to 60 s for a lock.

**Found and deliberately kept (maintainer's decision, 2026-11-02).**

- **The cosmic-ray filter stays as it is, although it removes real supernova detections.** It
  rejected 27 of 124 (22 %), all of them PSF-shaped (1.1–2.0 × the seeing), at 15.6–19.2 mag.
  L.A.Cosmic at its default contrast limit flags the core of a compact bright source on ZTF's
  ~1″ pixels. Requiring a cosmic ray to be sharper than the PSF would have recovered all 27, but
  it would also have passed about 1,200 more detections in the older campaigns. Every supernova
  was still confirmed from its remaining detections, so the smaller review load was kept.
- **The NEO linker's limits stay as they are:** at most 2°/day, at least 3 detections per night,
  and best-fit-first selection. The cost is measured above: fast or sparsely observed NEOs are
  found but are not linked into tracklets by the pipeline itself.
- **The fine-tuned braai v1 is not deployed** (section 4.3). The production d6_m7 weights stay
  in use.
- **The re-validation campaigns skip satellite naming** (Space-Track allows fewer than 300
  requests an hour, and each history window may be downloaded only once). Streaks are still
  detected and removed; they are just not named.

<details><summary><b>All 40 objects: published record vs this pipeline</b> (generated by <code>scripts/revalidate.py</code>)</summary>

<!-- results:start (generated by scripts/revalidate.py) -->
**NEOs** (published: MPC-accepted ZTF astrometry; JPL orbit class / H)

| # | object | class, H | ZTF obs (nights) | tier | score | found | offset MPC / JPL | tracklet | digest2 | braai med |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2026 OA4 | APO, 21.25 | 12 (3) | **not_observable** | — | 0/0 MPC exposures | —″ / —″ | n/a | — | — |
| 2 | 2026 MV1 | AMO, 20.90 | 8 (4) | **weak** | 40 | 7/7 MPC exposures | 0.48″ / 0.18″ | ✗ | — | 0.00 |
| 3 | 2026 OP4 | AMO, 19.71 | 3 (2) | **weak** | 40 | 3/3 MPC exposures | 0.49″ / 0.47″ | ✗ | — | 0.00 |
| 4 | 2026 MH3 | APO, 21.89 | 7 (2) | **weak** | 40 | 6/7 MPC exposures | 0.75″ / 0.65″ | ✗ | — | 0.00 |
| 5 | 2026 MJ2 | AMO, 20.51 | 3 (2) | **weak** | 40 | 2/3 MPC exposures | 0.59″ / 0.14″ | ✗ | — | 0.00 |
| 6 | 2026 NV1 | AMO, 21.44 | 2 (2) | **weak** | 30 | 2/2 MPC exposures | 0.58″ / 0.86″ | ✗ | — | 0.00 |
| 7 | 2026 LJ2 | AMO, 18.89 | 6 (2) | **weak** | 40 | 6/6 MPC exposures | 0.55″ / 0.35″ | ✗ | — | 0.00 |
| 8 | 2026 LN2 | AMO, 21.88 | 3 (2) | **weak** | 40 | 3/3 MPC exposures | 0.36″ / 0.24″ | ✗ | — | 0.01 |
| 9 | 530520 | APO, 21.85 | 8 (2) | **not_observable** | — | 0/0 MPC exposures | —″ / —″ | n/a | — | — |
| 10 | 2026 PM10 | AMO, 21.47 | 2 (1) | **weak** | 44 | 2/2 MPC exposures | 0.37″ / 0.66″ | ✗ | — | 0.00 |
| 11 | 2026 PA10 | AMO, 20.91 | 2 (1) | **not_observable** | — | 0/0 MPC exposures | —″ / —″ | n/a | — | — |
| 12 | 2026 NB | APO, 21.95 | 2 (1) | **not_observable** | — | 0/0 MPC exposures | —″ / —″ | n/a | — | — |
| 13 | 2026 MW1 | APO, 21.98 | 1 (1) | **likely** | 71 | 1/1 MPC exposures | 0.54″ / 0.75″ | ✓ | — | 0.00 |
| 14 | 2026 MF | APO, 20.73 | 3 (1) | **likely** | 56 | 3/3 MPC exposures | 0.44″ / 0.14″ | ✗ | — | 1.00 |
| 15 | 310737 | AMO, 17.92 | 4 (1) | **not_observable** | — | 0/0 MPC exposures | —″ / —″ | n/a | — | — |
| 16 | 2026 ND2 | AMO, 21.93 | not reported (JPL orbit) | **likely** | 50 | 9/9 MPC exposures | 0.28″ / 0.28″ | ✗ | — | 1.00 |
| 17 | 2026 KH1 | AMO, 21.30 | not reported (JPL orbit) | **weak** | 40 | 6/6 MPC exposures | 0.27″ / 0.27″ | ✗ | — | 0.00 |
| 18 | 2026 KX | AMO, 20.42 | not reported (JPL orbit) | **likely** | 50 | 9/10 MPC exposures | 0.29″ / 0.29″ | ✗ | — | 1.00 |
| 19 | 2026 MM | AMO, 19.09 | not reported (JPL orbit) | **likely** | 70 | 11/11 MPC exposures | 0.30″ / 0.30″ | ✓ | 87 | 0.58 |
| 20 | 2026 NC1 | AMO, 21.95 | not reported (JPL orbit) | **likely** | 50 | 8/9 MPC exposures | 0.24″ / 0.24″ | ✗ | — | 1.00 |

**Supernovae** (published: ZTF Bright Transient Survey peak; TNS type / redshift)

| # | object | type, z | BTS peak (date) | tier | score | found | offset | our brightest − peak | persistent | braai med |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SN2026ovz | SN II, 0.017569 | 15.62 (2026-06-15) | **confirmed** | 100 | 9/9 frames | 0.26″ | -0.08 | ✓ | 1.00 |
| 2 | SN2026ejy | SN II, 0.006 | 16.20 (2026-06-14) | **confirmed** | 100 | 5/5 frames | 0.26″ | -0.04 | ✓ | 1.00 |
| 3 | SN2026qtn | SN Ia-91T-like, 0.035 | 16.69 (2026-07-13) | **confirmed** | 100 | 7/7 frames | 0.30″ | -0.32 | ✓ | 1.00 |
| 4 | SN2026omv | SN Ia, 0.020127 | 16.75 (2026-06-23) | **confirmed** | 100 | 7/7 frames | 0.26″ | 0.06 | ✓ | 1.00 |
| 5 | SN2026qbu | SN Ia, 0.02 | 17.05 (2026-07-05) | **confirmed** | 88 | 8/8 frames | 0.22″ | -0.14 | ✓ | 1.00 |
| 6 | SN2026nlu | SN Ia, 0.0421 | 17.48 (2026-06-12) | **confirmed** | 100 | 4/4 frames | 0.27″ | -0.35 | ✓ | 1.00 |
| 7 | SN2026rik | SN Ia, 0.05 | 17.49 (2026-07-13) | **confirmed** | 75 | 3/3 frames | 0.13″ | -0.54 | ✓ | 0.00 |
| 8 | SN2026uzr | SN Ia, 0.043 | 17.55 (2026-07-29) | **confirmed** | 100 | 7/7 frames | 0.17″ | -0.04 | ✓ | 1.00 |
| 9 | SN2026qtz | SN Ia, 0.043 | 17.69 (2026-07-11) | **confirmed** | 100 | 6/6 frames | 0.46″ | -0.10 | ✓ | 1.00 |
| 10 | SN2026qdd | SN Ia, 0.0639776 | 17.76 (2026-07-11) | **confirmed** | 100 | 8/8 frames | 0.27″ | -0.38 | ✓ | 1.00 |
| 11 | SN2026nhq | SN Ia, 0.045 | 17.90 (2026-06-01) | **confirmed** | 75 | 5/5 frames | 0.21″ | -0.20 | ✓ | 0.02 |
| 12 | SN2026ohw | SN Ia, 0.05847534 | 17.91 (2026-06-14) | **confirmed** | 88 | 10/10 frames | 0.40″ | -0.15 | ✓ | 1.00 |
| 13 | SN2026ovp | SN Ia, 0.07 | 17.92 (2026-06-21) | **confirmed** | 100 | 9/9 frames | 0.33″ | 0.02 | ✓ | 1.00 |
| 14 | SN2026ogm | SN Ia, 0.059 | 17.95 (2026-06-17) | **confirmed** | 88 | 7/7 frames | 0.14″ | 0.06 | ✓ | 1.00 |
| 15 | SN2026ori | SN Ia, 0.069765 | 18.06 (2026-06-12) | **confirmed** | 75 | 6/6 frames | 0.29″ | -0.26 | ✓ | 0.00 |
| 16 | SN2026reb | SN IIn, 0.055 | 18.06 (2026-07-13) | **confirmed** | 100 | 6/6 frames | 0.23″ | -0.21 | ✓ | 1.00 |
| 17 | SN2026rhk | SN Ia, 0.052 | 18.14 (2026-07-04) | **confirmed** | 75 | 5/6 frames | 0.37″ | -0.06 | ✓ | 0.00 |
| 18 | SN2026ofv | SN Ia-91T-like, — | 18.18 (2026-06-12) | **confirmed** | 100 | 4/4 frames | 0.21″ | -0.19 | ✓ | 1.00 |
| 19 | SN2026jfz | SN II, 0.023066 | 18.21 (2026-06-14) | **confirmed** | 100 | 5/5 frames | 0.17″ | -0.03 | ✓ | 1.00 |
| 20 | SN2024aijq | SN II, 0.02 | 18.22 (2026-07-03) | **confirmed** | 88 | 8/8 frames | 0.47″ | 0.21 | ✓ | 1.00 |
<!-- results:end -->
</details>

The dashboard's **Re-validation** tab shows the same 40 objects. For each one it shows the
published record, every check with its value and rule, and each frame's science cutout centred
on the published position (red circle: our detection; blue: nothing detected there) beside our
difference-image cutout.

---

## 4. Case study: what the machine-learning steps add (and what they don't)

The pipeline has one learned model in its decision path, **braai**: a CNN real/bogus classifier
deployed by ZTF since 2019 (Duev et al. 2019, MNRAS 489, 3582). We also fine-tuned it on our own
frames (`models/braai_ft/v1`). The question is not "is braai accurate?" but **what it changes in
this pipeline's output**. Each figure is rebuilt from the database by `scripts/make_figures.py`.
The numbers behind them are in `docs/images/figures.json`.

### 4.1 Review load: 28,550 detections → 39

![funnel](docs/images/funnel.png)

Over 7 nights the Phaethon campaign produced **28,550** difference-image detections. Real objects
on those frames (Phaethon plus every catalogued asteroid SkyBoT lists there): **51**. The
classical filters remove 93 % of detections and keep 47 of the 51. Linking cuts the remainder to
124. braai applied to the **tracklet** leaves **39 detections, all of them real**. A person reviews
39 images instead of 28,550.

### 4.2 Where braai belongs: on the tracklet, not on each detection

![with and without ML](docs/images/with_without_ml.png)

The same filter-passed detections, decided four ways:

- **Classical filters only:** 47/51 real detections kept, with 2,028 others left to review.
- **braai ≥ 0.5 on each detection:** the others drop to 1, but 11 real detections are lost
  (36/51). Faint asteroids and trails score low.
- **Within-night linking:** all 47 kept, with 77 others.
- **Linking plus braai on the tracklet:** a tracklet is "high confidence" when at least 2 of its
  members score ≥ 0.5. This keeps 39/51 with **0** others.

The measured lesson is that braai as a hard per-detection cut would lose real objects. That is
why the pipeline uses it as a confidence tier on tracklets (`filtering.braai_min: null`) and
never as a per-detection gate. Its per-detection AUC on this campaign is high (0.96 against all other detections, 0.95 against the filter-passed ones); a high AUC
is still not the same thing as a safe cut.

### 4.3 Fine-tuning on our own data: mixed, so not deployed

![fine-tune](docs/images/braai_finetune.png)

Fine-tuning braai on our frames used injected point sources as "real" and filter-rejected
artefacts as "bogus", with held-out frames for testing. It raised recall on injected sources from
0.39 to 0.96. It also raised the share of real objects kept when only 1 % of everything else is
kept, from 0.71 to 0.91. The **operational AUC on real objects did not improve** (0.923 → 0.919,
21 real detections on held-out frames). By the deployment rule set before training ("deploy
only if better on the held-out real objects"), v1 is **not deployed**. The production d6_m7
weights remain in use.

### 4.4 Summary

| | without ML | with braai (as used) |
|---|---|---|
| detections a person reviews, Phaethon campaign | 124 (filters + linking) | **39** (tracklet tier) |
| real objects among them | 47 of 51 | 39 of 51; every one is real |
| real objects lost by a per-detection braai cut | n/a | 11 of 47 (measured; why it isn't used that way) |
| fine-tuned model | n/a | better on injections, not on real objects; **not deployed** |

The non-ML steps carry most of the accuracy: references taken before the window, calibrated
filters, motion-consistent linking, and position-plus-motion cross-matching. braai carries most
of the **review-time** saving, when it is applied at the right level.

---

## 5. Repository layout

```
transient_finder/        the pipeline package
  ingestion/             IRSA, ALeRCE, MPC, JPL Horizons, SBDB/BTS/TNS clients
  detection/             reference images, HOTPANTS, SExtractor
  classification/        braai client, cutouts, fine-tuning
  filtering/             H1 metrics, filters, injection calibration
  linking/  trails/  streaks/  crossref/  scoring/ (digest2)
  evaluation/            truth sets, filter/linking measurement, re-validation scoring
  pipeline.py            the stage orchestrator
scripts/                 one script per stage + measurement/validation scripts
dashboard/               Streamlit app (app.py), queries (data.py), image helpers
config/project_config.yaml   every threshold, with its source
docs/HOWTO.md            install / configure / run / dashboard / troubleshooting
docs/plan/               plans, decisions, findings (progress tracked there)
docs/validation/         measured evidence (JSON/CSV), incl. revalidation/
docs/images/             README figures (scripts/make_figures.py)
models/                  braai weights (MIT, Duev et al.) and the fine-tuned v1 (not deployed)
tests/                   unit, component, dashboard (AppTest), e2e; live tests opt-in
```

## 6. Tests

```fish
.venv/bin/python -m pytest -q          # offline suite: 375 tests
.venv/bin/python -m pytest -q -m live  # opt-in, against the real services
```

## 7. Credits and licences

- This code: MIT (see `LICENSE`).
- ZTF data: Caltech/IPAC IRSA (public survey data). Cite Bellm et al. 2019 and Masci et al. 2019
  when using ZTF.
- braai: Duev et al. 2019 (MIT). digest2: Keys et al. 2019 / MPC.
- HOTPANTS: Becker 2015 (MIT), built from upstream (`tools/hotpants-build/`). SExtractor:
  Bertin & Arnouts 1996.
- L.A.Cosmic via astroscrappy: van Dokkum 2001. Gaia DR3: ESA.
- SkyBoT: IMCCE. JPL SBDB and Horizons: NASA/JPL.
- MPC Observations API: Minor Planet Center.
- Bright Transient Survey: Fremling et al. 2020, Perley et al. 2020. Transient Name Server: IAU.
- Satellite element sets: Space-Track.org.
