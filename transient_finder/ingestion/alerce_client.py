from alerce.core import Alerce

from transient_finder.retry import retry_with_backoff


def cone_search(ra: float, dec: float, radius_arcsec: float) -> list[dict]:
    """ALeRCE cone search — known-object discovery/sanity-check, not a hard dependency for
    IRSA ingestion to proceed (ALeRCE returning nothing shouldn't block getting real FITS)."""
    client = Alerce()
    result = retry_with_backoff(
        client.query_objects,
        ra=ra,
        dec=dec,
        radius=radius_arcsec,
        survey="ztf",
        format="pandas",
        exceptions=(Exception,),
    )
    return result.to_dict(orient="records")
