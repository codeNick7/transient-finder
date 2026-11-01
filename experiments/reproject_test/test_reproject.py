import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from reproject import reproject_interp

def make_wcs(ra0, dec0, crpix, cdelt=0.0002778):
    w = WCS(naxis=2)
    w.wcs.crpix = crpix
    w.wcs.cdelt = [-cdelt, cdelt]
    w.wcs.crval = [ra0, dec0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w

shape = (200, 200)
source_ra, source_dec = 150.003, 10.002  # a fixed sky position for our injected "source"

# reference frame: pointed at (150.0, 10.0), crpix at image center
ref_wcs = make_wcs(150.0, 10.0, crpix=[100, 100])
ref_data = np.random.normal(100, 5, shape).astype(np.float32)
ref_px, ref_py = (float(v) for v in ref_wcs.world_to_pixel_values(source_ra, source_dec))
ref_data[int(round(ref_py)), int(round(ref_px))] += 1000
ref_hdu = fits.PrimaryHDU(data=ref_data, header=ref_wcs.to_header())

# science frame: same sky, but telescope pointed slightly differently (different crpix/crval)
sci_wcs = make_wcs(150.0015, 10.001, crpix=[97, 104])
sci_data = np.random.normal(100, 5, shape).astype(np.float32)
sci_px, sci_py = (float(v) for v in sci_wcs.world_to_pixel_values(source_ra, source_dec))
sci_data[int(round(sci_py)), int(round(sci_px))] += 1000
sci_hdu = fits.PrimaryHDU(data=sci_data, header=sci_wcs.to_header())

print(f"source lands at pixel ({ref_px:.1f},{ref_py:.1f}) in ref, ({sci_px:.1f},{sci_py:.1f}) in sci (different grids)")

reprojected, footprint = reproject_interp(sci_hdu, ref_hdu.header)

# after reprojection onto ref's grid, the source should now appear near ref's pixel location
peak_idx = np.unravel_index(np.nanargmax(reprojected), reprojected.shape)
print(f"peak in reprojected sci image at pixel (x={peak_idx[1]}, y={peak_idx[0]})")
print(f"expected near ref pixel (x={ref_px:.1f}, y={ref_py:.1f})")
offset = ((peak_idx[1] - ref_px)**2 + (peak_idx[0] - ref_py)**2) ** 0.5
print(f"offset between reprojected peak and expected ref position: {offset:.2f} pixels")
print("valid footprint fraction:", np.mean(footprint > 0))
