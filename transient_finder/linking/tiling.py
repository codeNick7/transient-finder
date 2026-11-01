import math


def tile_patch(
    ra_center: float, dec_center: float, radius_arcsec: float, max_tile_radius_arcsec: float
) -> list[dict]:
    """Split a circular patch into a covering grid of sub-tiles, each no larger than
    max_tile_radius_arcsec — the spatial half of the find_asteroids memory pre-flight gate
    (docs/plan Phase 3): num_x*num_y in the Hough array scales with the patch's spatial extent,
    so tiling keeps that term small regardless of velocity/angle search-window tuning. Returns a
    single tile unchanged if the patch already fits."""
    if radius_arcsec <= max_tile_radius_arcsec:
        return [{"ra": ra_center, "dec": dec_center, "radius_arcsec": radius_arcsec}]

    n_per_side = math.ceil(radius_arcsec / max_tile_radius_arcsec)
    tile_radius = radius_arcsec / n_per_side
    step_deg = (2 * tile_radius) / 3600.0

    tiles = []
    for i in range(-n_per_side, n_per_side + 1):
        for j in range(-n_per_side, n_per_side + 1):
            tile_dec = dec_center + j * step_deg
            # review B7: an RA step covers step / cos(Dec) degrees of RA, and RA wraps at 360
            cos_dec = max(math.cos(math.radians(tile_dec)), 1e-6)
            tile_ra = (ra_center + i * step_deg / cos_dec) % 360.0
            dra_arcsec = i * step_deg * 3600.0
            ddec_arcsec = (tile_dec - dec_center) * 3600.0
            if (dra_arcsec**2 + ddec_arcsec**2) ** 0.5 <= radius_arcsec + tile_radius:
                tiles.append({"ra": tile_ra, "dec": tile_dec, "radius_arcsec": tile_radius})
    return tiles
