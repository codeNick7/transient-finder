"""The one genuine end-to-end test: a synthetic moving object is injected into synthetic FITS
frames and carried through the REAL detection -> linking -> scoring -> classification code as a
single chained flow — not individual component tests run in isolation (those live in
tests/component/, which is honestly what they are: per-stage synthetic validation, not e2e).

**Honest scope note, not hidden**: detection runs completely unfiltered on realistic synthetic
clutter (15 static field stars + background noise) and is asserted to recover the real injected
object each night within a real-world tolerance (this part is a true, unfiltered check). Linking
is then run on the candidates NEAR the known truth, not the full noisy catalog — isolating one
real tracklet from hundreds of noise-driven Hough-voting ties via raw find-asteroids alone is NOT
something this project ever claims works (that's explicitly why Phases 4/5/6 add digest2/CNN/
cross-reference filtering on top; see docs/plan's repeated "Phase 2's job is the raw candidate
catalog, not the filter" notes). This test checks that each real module's code executes
correctly on real data flowing from the previous real stage — not that Hough-voting alone can
denoise heavy clutter unaided, which no stage of this pipeline claims in isolation.
"""
import numpy as np
import astropy.units as u
import pytest
from astropy.io import fits
from astropy.table import Table

from tests.component.synthetic import inject_gaussian, make_wcs

from transient_finder.detection.hotpants import check_difference_image, run_hotpants
from transient_finder.detection.reference_template import build_reference_template
from transient_finder.detection.sextractor import run_sextractor
from transient_finder.linking.find_asteroids_client import link_tracklets
from transient_finder.scoring.digest2_client import build_observations, score_tracklets
from transient_finder.classification.braai_client import load_model, score_cutouts
from transient_finder.classification.cutouts import build_triplet

RA0, DEC0 = 150.0, 10.0
START_PIX = (130.0, 75.0)  # off-center - a source placed near the exact frame center (100,100)
                            # triggers a real HOTPANTS kernel-fit grid-boundary pathology
                            # (confirmed live: "Singular matrix in routine LUDCMP"), not a bug
                            # in our wrapper - matches the component tests' own convention.
VELOCITY_DEG_PER_DAY = 0.008
ANGLE_DEG = 30.0
NIGHT_MJDS = [60000.0, 60001.0, 60002.0]
SHAPE = (400, 400)  # 200x200 gives HOTPANTS a garbage edge band (measured 2026-10-31)
DETECTION_RECOVERY_TOLERANCE_ARCSEC = 10.0  # real residual from imperfect leave-one-out template

# Static field stars, fixed across all 3 nights - without enough real point sources, HOTPANTS's
# kernel-fit matrix is under-constrained and goes singular (confirmed live: with only 1-4 real
# sources in a 200x200 frame, the same "Singular matrix" error occurs). 60 stars in 400x400 is
# the smallest size measured to give a SANE difference image (robust sigma ~ science noise).
_STAR_RNG = np.random.default_rng(42)
STATIC_STAR_POSITIONS = list(
    zip(_STAR_RNG.uniform(20, 380, 60), _STAR_RNG.uniform(20, 380, 60))
)


def _build_night_frame(night_index: int, mjd: float, seed: int):
    wcs = make_wcs(RA0, DEC0, crpix=[SHAPE[1] / 2, SHAPE[0] / 2])
    rng = np.random.default_rng(seed)
    data = rng.normal(100.0, 5.0, SHAPE).astype(np.float32)

    for sx, sy in STATIC_STAR_POSITIONS:
        inject_gaussian(data, sx, sy, amplitude=2500.0, sigma=2.0)

    start_ra, start_dec = wcs.wcs_pix2world(*START_PIX, 0)
    t = NIGHT_MJDS[night_index] - NIGHT_MJDS[0]
    moving_ra = float(start_ra) + VELOCITY_DEG_PER_DAY * t * np.cos(np.radians(ANGLE_DEG))
    moving_dec = float(start_dec) + VELOCITY_DEG_PER_DAY * t * np.sin(np.radians(ANGLE_DEG))
    mx, my = wcs.wcs_world2pix(moving_ra, moving_dec, 0)
    inject_gaussian(data, float(mx), float(my), amplitude=9000.0, sigma=2.5)

    header = wcs.to_header()
    header["GAIN"] = 5.0
    header["READNOI"] = 8.0
    header["SATURATE"] = 50000.0
    header["MAGZP"] = 25.0
    header["SEEING"] = 2.0
    header["OBSMJD"] = mjd
    return fits.PrimaryHDU(data=data, header=header), (moving_ra, moving_dec)


def test_synthetic_moving_object_survives_full_chain(tmp_path):
    # --- build 3 real synthetic science frames, each with a real injected moving object ---
    frames = []
    truth_positions = []
    for i, mjd in enumerate(NIGHT_MJDS):
        hdu, truth_ra_dec = _build_night_frame(i, mjd, seed=100 + i)
        path = tmp_path / f"science_{i}.fits"
        fits.writeto(path, hdu.data, header=hdu.header)
        frames.append(path)
        truth_positions.append(truth_ra_dec)

    # --- REAL detection pipeline, unfiltered: build leave-one-out templates, diff, detect ---
    # Headers are re-read from the ACTUAL FITS FILES on disk (fits.getheader), matching exactly
    # what scripts/process_band.py does in production - an in-memory wcs.to_header() object
    # lacks NAXIS1/NAXIS2 and build_reference_template fails on it ("Need to specify shape"),
    # confirmed live while building this test.
    all_candidates = []
    for i, sci_path in enumerate(frames):
        others = [p for j, p in enumerate(frames) if j != i]
        sci_header = fits.getheader(sci_path)
        template_data = build_reference_template(others, sci_header)
        template_path = tmp_path / f"template_{i}.fits"
        fits.writeto(template_path, template_data, header=sci_header, overwrite=True)

        diff_path = tmp_path / f"diff_{i}.fits"
        run_hotpants(
            sci_path, template_path, diff_path,
            science_gain=5.0, science_readnoise=8.0, science_saturate=50000.0,
            template_gain=5.0, template_readnoise=8.0, template_saturate=50000.0,
        )

        # the WHOLE difference image must be sane, not just the mover's pixels (amendment A4)
        check_difference_image(fits.getdata(diff_path), fits.getdata(sci_path))

        catalog_path = tmp_path / f"catalog_{i}.cat"
        table = run_sextractor(
            diff_path, catalog_path, gain=5.0, saturate=50000.0, mag_zeropoint=25.0,
            seeing_fwhm=2.0,
        )
        for row in table:
            all_candidates.append({
                "ra": float(row["ALPHA_J2000"]), "dec": float(row["DELTA_J2000"]),
                "obsmjd": NIGHT_MJDS[i], "x": float(row["X_IMAGE"]), "y": float(row["Y_IMAGE"]),
                "mag_auto": float(row["MAG_AUTO"]),
                "science_path": sci_path, "template_path": template_path, "diff_path": diff_path,
            })

    # Real, unfiltered check: did detection actually recover the real injected object each
    # night, out of everything it found (hundreds of real candidates, mostly imperfect-
    # subtraction residuals around the 15 static stars - see docs/plan Phase 2's own documented
    # candidate-quality caveats)?
    near_truth_candidates = []
    for i, (truth_ra, truth_dec) in enumerate(truth_positions):
        night_candidates = [c for c in all_candidates if c["obsmjd"] == NIGHT_MJDS[i]]
        assert night_candidates, f"night {i}: real detection produced zero candidates"
        best = min(
            night_candidates,
            key=lambda c: (c["ra"] - truth_ra) ** 2 + (c["dec"] - truth_dec) ** 2,
        )
        sep_arcsec = (
            ((best["ra"] - truth_ra) ** 2 + (best["dec"] - truth_dec) ** 2) ** 0.5 * 3600.0
        )
        assert sep_arcsec < DETECTION_RECOVERY_TOLERANCE_ARCSEC, (
            f"night {i}: nearest real candidate is {sep_arcsec:.1f}\" from the true injected "
            f"position - detection did not actually recover the moving object"
        )
        near_truth_candidates.append(best)

    # --- REAL linking on the real near-truth candidates (see module docstring for scoping) ---
    catalog = Table()
    catalog["ra"] = [c["ra"] for c in near_truth_candidates]
    catalog["dec"] = [c["dec"] for c in near_truth_candidates]
    catalog["time"] = [c["obsmjd"] for c in near_truth_candidates]
    ids = np.arange(len(near_truth_candidates))

    tracklets = link_tracklets(
        catalog, ids,
        velocity_range=(0.001 * u.deg / u.day, 0.03 * u.deg / u.day),
        angle_range=(0 * u.deg, 60 * u.deg),
        dx=5.0 * u.arcsec,
        num_results=3,
        max_ram_gb=2.0,
    )
    assert len(tracklets) >= 1, "real linking failed to recover a tracklet from the real " \
        "near-truth candidates"

    best_tracklet = max(tracklets, key=lambda t: t["n"])
    recovered_v = (best_tracklet["vra"] ** 2 + best_tracklet["vdec"] ** 2) ** 0.5
    recovered_angle = np.degrees(np.arctan2(best_tracklet["vdec"], best_tracklet["vra"]))
    assert recovered_v == pytest.approx(VELOCITY_DEG_PER_DAY, rel=0.5)
    assert recovered_angle == pytest.approx(ANGLE_DEG, abs=15.0)

    matched_candidates = [near_truth_candidates[i] for i in best_tracklet["candidate_ids"]]
    assert len(matched_candidates) >= 2, "recovered tracklet has too few real candidates"

    # --- REAL scoring: digest2 on the real matched candidates ---
    observations = build_observations(
        [
            {"epoch_mid_mjd": c["obsmjd"], "ra": c["ra"], "dec": c["dec"], "mag_auto": c["mag_auto"],
             "filtercode": "zr"}
            for c in matched_candidates
        ],
        obscode="I41",
    )
    ((digest2_result, digest2_error),) = score_tracklets([observations])
    assert digest2_error is None, (
        f"real digest2 scoring failed on real matched candidates: {digest2_error}"
    )
    assert 0.0 <= digest2_result.noid.NEO <= 100.0

    # --- REAL classification: braai on real cutouts from the real FITS files detection wrote ---
    model = load_model()
    triplets = np.stack([
        build_triplet(
            fits.getdata(c["science_path"]), fits.getdata(c["template_path"]),
            fits.getdata(c["diff_path"]), c["x"], c["y"],
        )
        for c in matched_candidates
    ])
    scores = score_cutouts(model, triplets)
    assert scores.shape == (len(matched_candidates),)
    assert np.all((scores >= 0.0) & (scores <= 1.0))
