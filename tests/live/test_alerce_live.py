import pytest

from transient_finder.ingestion import alerce_client

pytestmark = pytest.mark.live


def test_cone_search_returns_a_list():
    # Non-blocking discovery query — asserting it runs end-to-end without error is the point,
    # not a specific count (ALeRCE's object catalog at this patch may be empty).
    result = alerce_client.cone_search(ra=30.0, dec=10.0, radius_arcsec=300)
    assert isinstance(result, list)
