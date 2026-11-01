from transient_finder.linking.tiling import tile_patch


def test_single_tile_when_patch_already_fits():
    tiles = tile_patch(30.0, 10.0, radius_arcsec=300, max_tile_radius_arcsec=600)
    assert tiles == [{"ra": 30.0, "dec": 10.0, "radius_arcsec": 300}]


def test_multi_tile_covers_the_patch_when_too_large():
    tiles = tile_patch(30.0, 10.0, radius_arcsec=3600, max_tile_radius_arcsec=600)
    assert len(tiles) > 1
    for tile in tiles:
        assert tile["radius_arcsec"] <= 600
        dra = (tile["ra"] - 30.0) * 3600.0
        ddec = (tile["dec"] - 10.0) * 3600.0
        # every tile center must lie within the original patch (plus its own radius margin)
        assert (dra**2 + ddec**2) ** 0.5 <= 3600 + tile["radius_arcsec"]

    # the grid must actually reach near the patch's edge, not just cluster at the center
    max_offset = max(
        ((t["ra"] - 30.0) * 3600.0) ** 2 + ((t["dec"] - 10.0) * 3600.0) ** 2 for t in tiles
    ) ** 0.5
    assert max_offset > 1800
