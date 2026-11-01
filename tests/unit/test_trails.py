"""H5 trail measurement: the moment length formula on a real-shaped trail kernel, fragment merging
(collinear fragments join, a parallel neighbour and a crossing source do not), stadium photometry
recovers the injected flux, and the sky rate comes out of the WCS."""
import numpy as np
import pytest

from tests.component.synthetic import make_wcs
from transient_finder.filtering.calibration import trail_kernel
from transient_finder.trails import measure as T

CFG = {"corridor_seeing": 1.0, "gap_seeing": 1.5, "round_elong": 1.6, "max_angle_diff_deg": 20.0, "max_trail_px": 200.0}


def _gauss_psf(sigma=1.5, half=12):
    yy, xx = np.indices((2 * half + 1, 2 * half + 1))
    p = np.exp(-((xx - half) ** 2 + (yy - half) ** 2) / (2 * sigma ** 2))
    return p / p.sum()


def _moments(k):
    yy, xx = np.indices(k.shape)
    w = k / k.sum()
    mx, my = (w * xx).sum(), (w * yy).sum()
    cxx, cyy, cxy = (w * (xx - mx) ** 2).sum(), (w * (yy - my) ** 2).sum(), (w * (xx - mx) * (yy - my)).sum()
    ev = np.linalg.eigvalsh([[cxx, cxy], [cxy, cyy]])
    return np.sqrt(ev[1]), np.sqrt(ev[0])     # A, B


@pytest.mark.parametrize("length", [6.0, 10.0, 25.0])
def test_moment_length_recovers_the_true_length(length):
    a, b = _moments(trail_kernel(_gauss_psf(), length, 33.0))
    assert T.trail_length(a, b) == pytest.approx(length, rel=0.03)
    assert T.trail_length(1.5, 1.5) == 0.0


def test_collinear_fragments_merge_and_neighbours_do_not():
    # a 40-px trail along +30 deg split into 3 fragments, a parallel source 6 px across, a crossing source
    u = np.array([np.cos(np.radians(30)), np.sin(np.radians(30))])
    centres = [np.array([500.0, 500.0]) + u * d for d in (-14.0, 0.0, 14.0)]
    x = [c[0] for c in centres] + [500.0 - 6 * u[1], 520.0]
    y = [c[1] for c in centres] + [500.0 + 6 * u[0], 470.0]
    a = np.array([4.0, 4.0, 4.0, 4.0, 4.0]); b = np.full(5, 1.5)
    theta = np.array([30.0, 31.0, 29.0, 30.0, -60.0]); elong = a / b
    trails = T.merge_fragments([1], np.array(x), np.array(y), a, b, theta, elong, seeing_px=3.0, cfg=CFG)
    assert sorted(trails[0]["members"]) == [0, 1, 2]
    assert trails[0]["length_px"] == pytest.approx(28.0 + 2 * T.trail_length(4.0, 1.5) / 2, rel=0.01)
    assert (trails[0]["x"], trails[0]["y"]) == (pytest.approx(500.0), pytest.approx(500.0))


def test_misaligned_elongated_neighbour_on_the_axis_does_not_join():
    x, y = np.array([100.0, 110.0]), np.array([100.0, 100.0])
    a, b = np.array([4.0, 4.0]), np.array([1.5, 1.5])
    trails = T.merge_fragments([0], x, y, a, b, np.array([0.0, 70.0]), a / b, seeing_px=3.0, cfg=CFG)
    assert trails[0]["members"] == [0]


def test_stadium_photometry_recovers_injected_trail_flux():
    rng = np.random.default_rng(2)
    psf = _gauss_psf(1.6)
    k = trail_kernel(psf, 20.0, 20.0)
    img = rng.normal(0, 2.0, (200, 200)).astype(np.float32)
    h = k.shape[0] // 2
    img[100 - h:100 + h + 1, 100 - h:100 + h + 1] += 5000.0 * k
    radius = 2.0 * 1.6 * T.FWHM_PER_SIGMA / 2 * 2      # 2 x FWHM
    flux, npix = T.trail_flux(img, {"x": 101.0, "y": 101.0, "length_px": 20.0, "theta_deg": 20.0}, radius,
                              T.aperture_correction(psf, radius, 20.0, 20.0))
    assert flux == pytest.approx(5000.0, rel=0.03) and npix > 0
    # a tight aperture (0.6 FWHM) loses a known fraction of the PSF: the aperture correction restores it
    tight = 0.6 * 1.6 * T.FWHM_PER_SIGMA
    ap = T.aperture_correction(psf, tight, 20.0, 20.0)
    assert ap < 0.9 and T.aperture_correction(psf, tight) < ap        # a point loses more than a trail
    flux_tight, _ = T.trail_flux(img, {"x": 101.0, "y": 101.0, "length_px": 20.0, "theta_deg": 20.0}, tight, ap)
    assert flux_tight == pytest.approx(5000.0, rel=0.03)


def test_sky_motion_rate_and_position_angle_from_the_wcs():
    wcs = make_wcs(150.0, 10.0, [200, 200], cdelt=1.0 / 3600)   # 1"/px, east = -x, north = +y
    m = T.sky_motion(wcs, {"x": 200.0, "y": 200.0, "length_px": 10.0, "theta_deg": 90.0}, exptime_s=30.0)
    assert m["length_arcsec"] == pytest.approx(10.0, rel=1e-3)
    assert m["rate_arcsec_h"] == pytest.approx(1200.0, rel=1e-3)
    assert min(m["pa_deg_mod180"], 180 - m["pa_deg_mod180"]) == pytest.approx(0.0, abs=0.1)   # along +y = north
