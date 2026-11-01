import pytest

from transient_finder.crossref import gaia_client

pytestmark = pytest.mark.live

J2016_MJD = 57388.5          # 2016-01-01T12:00 ~ Gaia DR3 reference epoch J2016.0
EPOCH_2024_MJD = 60671.5     # 2024-12-27, the 2024 YR4 frame's night
MAX_PM = 10.4

# Barnard's star, Gaia DR3: the largest known stellar proper motion (~10.4"/yr), so the one
# real star where evaluating the catalog at the WRONG epoch fails by ~90" over 2016->2024.
BARNARD_ID = "4472832130942575872"
BARNARD_J2016 = (269.44850252544, 4.73942005111)
BARNARD_PM_MAS_YR = (-801.551, 10362.394)  # pmra*cos(dec), pmdec


def test_cone_search_returns_structured_results_at_a_star_rich_field():
    # Verified live during Phase 6 planning: this exact RA/Dec/radius returns 2 real Gaia stars.
    results = gaia_client.cone_search(30.0, 10.0, 60, J2016_MJD, MAX_PM)
    assert len(results) >= 1
    for r in results:
        assert "source_id" in r
        assert 0.0 <= r["separation_arcsec"] <= 60.0


def test_cone_search_returns_empty_list_not_error_when_nothing_found():
    results = gaia_client.cone_search(30.0, 10.0, 3, J2016_MJD, MAX_PM)
    assert results == []


def test_barnards_star_is_found_where_it_is_at_the_frame_epoch_not_at_j2016():
    (expected,) = gaia_client.propagate_to_epoch(
        [{"ra": BARNARD_J2016[0], "dec": BARNARD_J2016[1],
          "pmra": BARNARD_PM_MAS_YR[0], "pmdec": BARNARD_PM_MAS_YR[1]}], EPOCH_2024_MJD)

    at_2024_position = gaia_client.cone_search(expected["ra_epoch"], expected["dec_epoch"], 3,
                                               EPOCH_2024_MJD, MAX_PM)
    assert [m["source_id"] for m in at_2024_position][:1] == [BARNARD_ID]
    assert at_2024_position[0]["pm_applied"] is True

    # ...and NOT at its J2016 catalog position in a 2024 frame - it has moved ~93" away
    at_catalog_position = gaia_client.cone_search(*BARNARD_J2016, 3, EPOCH_2024_MJD, MAX_PM)
    assert BARNARD_ID not in [m["source_id"] for m in at_catalog_position]
