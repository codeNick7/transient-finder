from transient_finder.ingestion import irsa_client


def test_frame_download_url_matches_confirmed_pattern():
    # Real frame metadata from a live IRSA query during Phase 1 planning — the resulting URL
    # was confirmed with a live HTTP 200 (37.8MB file).
    frame = {
        "filefracday": "20260822469826",
        "field": "503",
        "ccdid": "6",
        "qid": "3",
        "filtercode": "zi",
    }
    url = irsa_client.frame_download_url(frame)
    assert url == (
        "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/2026/0822/469826/"
        "ztf_20260822469826_000503_zi_c06_o_q3_sciimg.fits"
    )


def test_search_science_frames_parses_csv(monkeypatch):
    csv_text = (
        "obsdate,filtercode,field,ccdid,qid,filefracday\n"
        "2026-08-22 11:16:34.124+00,zi,503,6,3,20260822469826\n"
        "2026-08-21 09:43:30.629+00,zi,503,6,3,20260821391821\n"
    )

    class FakeResponse:
        text = csv_text

        def raise_for_status(self):
            pass

    def fake_get(url, params=None, timeout=None):
        assert url == irsa_client.IRSA_METADATA_URL
        assert params["POS"] == "30.0,10.0"
        return FakeResponse()

    monkeypatch.setattr(irsa_client.requests, "get", fake_get)

    frames = irsa_client.search_science_frames(30.0, 10.0, "2026-08-21", "2026-08-24")
    assert len(frames) == 2
    assert frames[0]["filtercode"] == "zi"
