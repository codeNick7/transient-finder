from astropy.io import fits

from tests.component.synthetic import inject_gaussian, make_frame
from transient_finder.detection.sextractor import run_sextractor


def test_run_sextractor_recovers_injected_source(tmp_path):
    hdu = make_frame((200, 200), ra0=150.0, dec0=10.0, crpix=[100, 100], seed=42)
    x0, y0 = 120.0, 80.0
    inject_gaussian(hdu.data, x0, y0, amplitude=2000.0, sigma=2.5)

    image_path = tmp_path / "sci.fits"
    fits.writeto(image_path, hdu.data, header=hdu.header)

    table = run_sextractor(
        image_path, tmp_path / "cat.txt",
        gain=5.0, saturate=50000.0, mag_zeropoint=25.0, seeing_fwhm=2.0,
    )

    assert len(table) >= 1
    distances = ((table["X_IMAGE"] - (x0 + 1)) ** 2 + (table["Y_IMAGE"] - (y0 + 1)) ** 2) ** 0.5
    assert distances.min() < 2.0
