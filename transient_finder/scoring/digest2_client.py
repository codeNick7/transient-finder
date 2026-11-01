import sqlite3

from digest2 import ClassificationResult, Digest2, Observation
from digest2.model import ensure_obscodes
# digest2's own band->V correction (same table as its C code). Private API, so its values for
# our bands are pinned by tests/unit/test_digest2_client.py - an upgrade changing them fails there.
from digest2.observation import _update_magnitude as digest2_to_v_band

# SExtractor's own "undefined magnitude" sentinel (confirmed in Phase 2 — negative-flux diff
# pixels get MAG_AUTO=99.0), mapped to digest2's own "no magnitude" sentinel (mag=0.0). These
# are two different tools' conventions; conflating them would silently feed a nonsense
# magnitude into the classifier.
SEXTRACTOR_UNDEFINED_MAG = 99.0

# ZTF filter codes -> MPC/digest2 band letters. Real finding (amendment V6): digest2 applies its
# band->V correction only inside its file parsers; an Observation built directly passes `mag`
# through as if it were V. So the correction is applied here, explicitly.
ZTF_TO_MPC_BAND = {"zg": "g", "zr": "r", "zi": "i"}


def build_observations(candidate_rows: list[sqlite3.Row], obscode: str) -> list[Observation]:
    """Build Observations in ascending-time order. digest2.classify_tracklet REQUIRES ascending
    time order and fails with an unhelpful generic "Invalid input (need >=2 obs with motion and
    time span)" if given descending/unsorted order — confirmed live with real Phase 3 data: a
    real tracklet with genuine ~0.04 deg/day motion failed with exactly that message purely
    because `WHERE id IN (...)` doesn't guarantee row order, and reversing the (working) order
    reproduced the same failure. Sorting here protects every caller, not just this phase's.
    Times are MID-EXPOSURE (epoch_mid_mjd, amendment T2) - the MPC/ADES convention for an
    observation's time, and the epoch a (possibly trailed) source's centroid corresponds to."""
    candidate_rows = sorted(candidate_rows, key=lambda row: row["epoch_mid_mjd"])
    observations = []
    for row in candidate_rows:
        if row["filtercode"] not in ZTF_TO_MPC_BAND:
            raise ValueError(f"unknown ZTF filtercode {row['filtercode']!r} - no band correction defined")
        band = ZTF_TO_MPC_BAND[row["filtercode"]]
        mag_auto = row["mag_auto"]
        # a frame ZTF flags with bit 25 has unreliable photometry (used for astrometry only):
        # give digest2 "no magnitude" rather than a doubtful one
        unreliable = "photometry_unreliable" in row.keys() and row["photometry_unreliable"]
        mag = 0.0 if unreliable or mag_auto is None or mag_auto >= SEXTRACTOR_UNDEFINED_MAG else mag_auto
        observations.append(
            Observation(
                mjd=row["epoch_mid_mjd"],
                ra=row["ra"],
                dec=row["dec"],
                mag=digest2_to_v_band(band, mag),  # 0.0 (= no magnitude) stays 0.0
                band=band,
                obscode=obscode,
            )
        )
    return observations


def score_tracklets(
    tracklet_observation_lists: list[list[Observation]],
) -> list[tuple[ClassificationResult | None, str | None]]:
    """Score multiple tracklets through a single Digest2() context (avoids reloading the
    model/obscodes file per tracklet — confirmed usage pattern from docs/research §4a).
    Returns (result, error) pairs — one tracklet's failure (e.g. digest2's own "need >=2 obs
    with motion and time span" for a degenerate near-zero-velocity tracklet, confirmed with real
    data in Phase 4) must not abort the whole batch."""
    results = []
    # digest2 only LOOKS for its observatory-codes file; a fresh install has none until this
    # downloads it once from the MPC into the package's data/ (found in a clean-checkout test,
    # 2026-11-02 - our own venv had it from setup, so every test passed here)
    ensure_obscodes()
    with Digest2() as d2:
        for observations in tracklet_observation_lists:
            try:
                results.append((d2.classify_tracklet(observations), None))
            except Exception as exc:
                results.append((None, str(exc)))
    return results
