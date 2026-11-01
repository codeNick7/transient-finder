import pytest

from transient_finder.crossref import skybot_client

pytestmark = pytest.mark.live

# Real 2024 YR4 ground truth (docs/validation/2024_yr4_ground_truth.json).
YR4_RA, YR4_DEC, YR4_MJD = 132.984067, 0.507861, 60671.421285


def test_cone_search_finds_2024_yr4_at_wide_radius():
    # Confirmed live during Phase 6 planning: a 3" radius finds nothing (real ephemeris
    # residual during this object's close approach - see docs/plan Phase 6), but 300" finds it.
    results = skybot_client.cone_search(YR4_RA, YR4_DEC, YR4_MJD, radius_arcsec=300, obscode="I41")
    assert any(r["name"] == "2024 YR4" for r in results)


def test_cone_search_at_strict_radius_misses_this_real_close_approach_case():
    # Documents the real finding, not a bug: this specific fast/close NEO's true position is
    # too far from SkyBoT's own ephemeris for the normal 3" convention to catch it.
    results = skybot_client.cone_search(YR4_RA, YR4_DEC, YR4_MJD, radius_arcsec=3, obscode="I41")
    assert results == []
