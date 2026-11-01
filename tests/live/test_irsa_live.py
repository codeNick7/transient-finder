"""Integration smoke tests against the real IRSA service: do our query/URL-building functions
still match the real external API today? These are NOT deterministic regression tests — they
can fail because IRSA is down, slow, or changed its schema, none of which is our bug. That's why
`live` tests are excluded from the default `pytest` run (see pytest.ini) and must be run
explicitly (`pytest -m live`). See tests/component/ for per-stage synthetic validation and
tests/e2e/ for the one real chained pipeline test — neither depends on external uptime."""
import pytest

from transient_finder.ingestion import irsa_client

pytestmark = pytest.mark.live

# The patch/date window verified during Phase 1 planning to have real ZTF coverage.
TEST_RA, TEST_DEC = 30.0, 10.0
TEST_START, TEST_END = "2026-08-21", "2026-08-24"


def test_search_science_frames_returns_known_frames():
    frames = irsa_client.search_science_frames(TEST_RA, TEST_DEC, TEST_START, TEST_END)
    assert len(frames) >= 8


def test_download_frame_actually_downloads_real_data(tmp_path):
    # Exercises OUR code end-to-end (frame_download_url + download_frame), not a bare
    # requests.head() that only checks the external service is up without running anything of
    # ours beyond URL construction (already covered by a unit test with a mocked frame).
    frames = irsa_client.search_science_frames(TEST_RA, TEST_DEC, TEST_START, TEST_END)
    url = irsa_client.frame_download_url(frames[0])
    dest = tmp_path / "frame.fits"

    irsa_client.download_frame(url, dest)

    assert dest.exists()
    assert dest.stat().st_size > 1_000_000  # a real ZTF science frame, not a stub/error page
