import numpy as np
from astropy.io import fits

from tests.component.synthetic import inject_gaussian, make_frame
from transient_finder.detection.reference_template import build_reference_template


def test_build_reference_template_aligns_and_recovers_source(tmp_path):
    # Two reference frames pointed slightly differently, both with a source injected at the
    # SAME fixed sky position — ports the pointing-offset check from
    # experiments/reproject_test/test_reproject.py now that real code exists for this step.
    target_hdu = make_frame((150, 150), ra0=150.0, dec0=10.0, crpix=[75, 75], seed=1)

    ref_paths = []
    for i, (crpix, seed) in enumerate([([73, 77], 2), ([76, 74], 3)]):
        hdu = make_frame((150, 150), ra0=150.0, dec0=10.0, crpix=crpix, seed=seed)
        # inject at a fixed sky position by using the same world->pixel transform as target
        from astropy.wcs import WCS
        target_wcs = WCS(target_hdu.header)
        ra, dec = target_wcs.wcs_pix2world(90, 60, 0)
        frame_wcs = WCS(hdu.header)
        px, py = frame_wcs.wcs_world2pix(ra, dec, 0)
        inject_gaussian(hdu.data, float(px), float(py), amplitude=3000.0, sigma=2.5)
        path = tmp_path / f"ref_{i}.fits"
        fits.writeto(path, hdu.data, header=hdu.header)
        ref_paths.append(path)

    template = build_reference_template(ref_paths, target_hdu.header)

    assert template.shape == (150, 150)
    peak_y, peak_x = np.unravel_index(np.nanargmax(template), template.shape)
    offset = ((peak_x - 90) ** 2 + (peak_y - 60) ** 2) ** 0.5
    assert offset < 2.0
