from digest2 import Observation

from transient_finder.scoring.digest2_client import score_tracklets

VALID_CLASSES = {
    "Int", "NEO", "N22", "N18", "MC", "Hun", "Pho", "MB1", "Pal", "Han",
    "MB2", "MB3", "Hil", "JTr", "JFC",
}


def test_classify_tracklet_returns_valid_structural_output():
    # Real digest2 call (CPU-only, no network — obscodes cached locally since Phase 0).
    # Does NOT assert a specific fast/slow directional NEO-score claim — that was tested and
    # disproven during Phase 4 planning (both scored ~99-100% NEO at this geometry). This test
    # only asserts the output is structurally valid.
    observations = [
        Observation(mjd=60000.0 + t / 24.0, ra=150.0 + 1.0 * (t / 24.0), dec=10.0,
                    mag=18.0, band="V", obscode="I41")
        for t in (0.0, 1.0, 2.0)
    ]

    ((result, error),) = score_tracklets([observations])
    assert error is None

    for scores in (result.raw, result.noid):
        for class_name, value in scores.items():
            assert class_name in VALID_CLASSES
            assert 0.0 <= value <= 100.0

    assert 0.0 <= result.noid.NEO <= 100.0
    assert result.top_class in VALID_CLASSES


def test_degenerate_zero_motion_tracklet_fails_gracefully_not_crash():
    # Confirmed with real Phase 3 data: a tracklet with ~zero motion (a static noise artifact
    # aligned across nights by chance, not a real moving object) makes digest2 raise
    # "Invalid input (need >=2 obs with motion and time span)" — score_tracklets must capture
    # this as a per-tracklet (result=None, error=str) pair, not propagate the exception and
    # abort the whole batch.
    observations = [
        Observation(mjd=60000.0 + t, ra=150.0, dec=10.0, mag=18.0, band="V", obscode="I41")
        for t in (0.0, 1.0, 2.0)
    ]

    ((result, error),) = score_tracklets([observations])
    assert result is None
    assert error is not None
