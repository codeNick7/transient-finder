"""Injection helpers (amendment H1.5): the empirical PSF reproduces the stars it is built from, the
S/N formula gives the S/N it promises on real noise, trails have the requested length/angle."""
import numpy as np
import pytest

from transient_finder.filtering import calibration as C


def _star_field(rng, sigma=1.7, n=40, shape=(400, 400)):
    img = rng.normal(100.0, 3.0, shape)
    yy, xx = np.indices(shape)
    pos = []
    for _ in range(n):
        x, y = rng.uniform(30, shape[1] - 30), rng.uniform(30, shape[0] - 30)
        img += 5000.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
        pos.append((x + 1, y + 1))  # FITS 1-indexed
    return img, pos


def _moments(k):
    yy, xx = np.indices(k.shape)
    w = k / k.sum()
    mx, my = (w * xx).sum(), (w * yy).sum()
    return mx, my, np.sqrt((w * (xx - mx) ** 2).sum()), np.sqrt((w * (yy - my) ** 2).sum())


def test_empirical_psf_recovers_the_true_gaussian_width_and_centre():
    img, pos = _star_field(np.random.default_rng(3))
    psf = C.empirical_psf(img, pos)
    mx, my, sx, sy = _moments(psf)
    assert psf.sum() == pytest.approx(1.0)
    assert (mx, my) == (pytest.approx(C.PSF_HALF, abs=0.05), pytest.approx(C.PSF_HALF, abs=0.05))
    assert sx == pytest.approx(1.7, rel=0.06) and sy == pytest.approx(1.7, rel=0.06)


def test_empirical_psf_refuses_too_few_stars():
    img, pos = _star_field(np.random.default_rng(3), n=3)
    with pytest.raises(ValueError, match="usable PSF stars"):
        C.empirical_psf(img, pos)


def test_flux_for_snr_gives_that_optimal_snr_on_gaussian_noise():
    rng = np.random.default_rng(7)
    img, pos = _star_field(rng)
    psf = C.empirical_psf(img, pos)
    sigma, target = 4.0, 8.0
    flux = C.flux_for_snr(target, sigma, psf)
    measured = []
    for _ in range(400):  # optimal (matched-filter) estimate on fresh noise
        stamp = rng.normal(0, sigma, psf.shape) + flux * psf
        f_hat = (stamp * psf).sum() / (psf ** 2).sum()
        measured.append(f_hat / (sigma / np.sqrt((psf ** 2).sum())))
    assert np.mean(measured) == pytest.approx(target, rel=0.03)
    assert np.std(measured) == pytest.approx(1.0, rel=0.15)


def test_trail_kernel_has_the_requested_length_and_angle():
    yy, xx = np.indices((25, 25))
    psf = np.exp(-((xx - 12) ** 2 + (yy - 12) ** 2) / (2 * 1.5 ** 2)); psf /= psf.sum()
    k = C.trail_kernel(psf, length_px=20.0, angle_deg=0.0)
    mx, my, sx, sy = _moments(k)
    assert k.sum() == pytest.approx(1.0)
    # uniform segment of length L convolved with the PSF: variance = L^2/12 + sigma^2
    assert sx == pytest.approx(np.sqrt(20.0 ** 2 / 12 + 1.5 ** 2), rel=0.03)
    assert sy == pytest.approx(1.5, rel=0.05)
    k90 = C.trail_kernel(psf, length_px=20.0, angle_deg=90.0)
    assert _moments(k90)[3] == pytest.approx(sx, rel=0.03)


def test_add_source_puts_the_flux_at_the_fits_position():
    img = np.zeros((100, 100), dtype=np.float32)
    yy, xx = np.indices((25, 25))
    psf = np.exp(-((xx - 12) ** 2 + (yy - 12) ** 2) / 4.0); psf /= psf.sum()
    C.add_source(img, psf, x=40.3, y=60.0, flux=1000.0)
    assert img.sum() == pytest.approx(1000.0, rel=1e-3)
    mx, my, _, _ = _moments(img)
    assert (mx + 1, my + 1) == (pytest.approx(40.3, abs=0.02), pytest.approx(60.0, abs=0.02))


def test_threshold_report_percentiles():
    v = np.arange(1, 101, dtype=float)
    assert C.threshold_report(v, 0.99, "min") == pytest.approx(1.99)
    assert C.threshold_report(v, 0.99, "max") == pytest.approx(99.01)
    with pytest.raises(ValueError):
        C.threshold_report(np.array([np.nan]), 0.99, "min")


def test_radial_density_profile_normalises_by_usable_area_and_finds_the_halo():
    rng = np.random.default_rng(5)
    usable = np.ones((400, 400), dtype=bool)
    usable[:, :100] = False                                   # no coverage on the left
    bg = rng.uniform([100, 0], [400, 400], size=(4000, 2)) + 1   # uniform background, FITS coords
    star = np.array([[250.0, 200.0]])
    halo_r = rng.uniform(0, 20, 400); halo_t = rng.uniform(0, 2 * np.pi, 400)
    halo = np.c_[250 + halo_r * np.cos(halo_t), 200 + halo_r * np.sin(halo_t)]
    cands = np.vstack([bg, halo])
    edges = np.arange(0, 100, 10.0)
    prof = C.radial_density_profile(star, cands, edges, usable)
    background = len(bg) / usable.sum()
    assert prof[5:] == pytest.approx(background, rel=0.35)          # far annuli: background only
    assert prof[0] > 10 * background and prof[1] > 5 * background  # halo inside 20 px
    assert C.exclusion_radius(prof, edges, background) == 20.0
    edge_star = np.array([[105.0, 200.0]])                           # half its annuli unusable
    prof_edge = C.radial_density_profile(edge_star, bg, edges, usable)
    assert np.nanmean(prof_edge[3:]) == pytest.approx(background, rel=0.35)


def test_exclusion_radius_requires_contiguous_excess_from_the_centre():
    edges = np.array([0, 10, 20, 30.0])
    assert C.exclusion_radius(np.array([1.0, 5.0, 5.0]), edges, background=1.0) == 0.0
    assert C.exclusion_radius(np.array([5.0, 1.0, 5.0]), edges, background=1.0) == 10.0


def test_masked_core_does_not_end_the_zone_but_a_conclusive_clean_annulus_does():
    edges = np.array([0, 10, 20, 30, 40.0])
    prof = np.array([np.nan, 0.0, 5.0, 0.1])             # core masked, tiny annulus empty, halo, clean (= bg)
    area = np.array([0.0, 2.0, 1000.0, 1000.0])          # background 0.1/px -> expected 0, 0.2, 100, 100
    assert C.exclusion_radius(prof, edges, background=0.1, area=area) == 30.0
    area_small = np.array([0.0, 2.0, 1000.0, 50.0])      # last annulus inconclusive -> zone continues
    assert C.exclusion_radius(prof, edges, background=0.1, area=area_small) == 40.0
