"""Within-night linker (A6.1/A6.2): movers across the configured speed range are found among noise
detections, stationary sources are not linked, each detection is used once, the speed limits
hold, and frames of different filters link together."""
import numpy as np
import pytest

from transient_finder.linking import intra_night as L

CFG = {"v_min_deg_day": 0.05, "v_max_deg_day": 2.0, "sigma_pos_arcsec": 0.3, "n_sigma": 5.0,
       "min_link_radius_arcsec": 1.0, "min_points": 3, "max_rms_arcsec": 1.0}
EPOCHS = 59218.08 + np.arange(5) * 3.5 / 1440      # Phaethon-like: 5 frames 3.5 min apart


def _night(movers, n_noise=400, stationary=(), seed=0, epochs=EPOCHS, sigma=0.15, drop=()):
    """movers: list of (x0, y0, vx, vy) arcsec, arcsec/h. Returns frames + the true id sets."""
    rng = np.random.default_rng(seed)
    frames, truth, next_id = [], {m: [] for m in range(len(movers))}, 0
    for k, t in enumerate(epochs):
        xy, ids = [], []
        dt_h = (t - epochs[0]) * 24
        for m, (x0, y0, vx, vy) in enumerate(movers):
            if (m, k) in drop:
                continue
            xy.append((x0 + vx * dt_h + rng.normal(0, sigma), y0 + vy * dt_h + rng.normal(0, sigma)))
            ids.append(next_id); truth[m].append(next_id); next_id += 1
        for sx, sy in stationary:
            xy.append((sx + rng.normal(0, sigma), sy + rng.normal(0, sigma))); ids.append(next_id); next_id += 1
        for _ in range(n_noise):
            xy.append(tuple(rng.uniform(-1800, 1800, 2))); ids.append(next_id); next_id += 1
        frames.append(L.Frame(epoch_mjd=t, xy=np.array(xy), ids=np.array(ids), label=f"f{k}"))
    return frames, truth


@pytest.mark.parametrize("speed_deg_day", [0.1, 0.5, 1.21, 1.9])
def test_mover_is_recovered_with_its_velocity_among_noise(speed_deg_day):
    v = speed_deg_day * 150.0
    frames, truth = _night([(100.0, -50.0, v * np.cos(0.7), v * np.sin(0.7))], seed=int(speed_deg_day * 10))
    found = L.find_tracklets(frames, CFG)
    match = [r for r in found if set(r["candidate_ids"]) == set(truth[0])]
    assert len(match) == 1
    # within 4 sigma of the fit's own velocity error (per component, so x sqrt(2) for the speed)
    assert abs(match[0]["speed_arcsec_h"] - v) <= 4 * np.sqrt(2) * match[0]["sigma_v"]
    assert len(found) <= 2      # noise (400/frame over 1 deg^2) makes at most a stray chance tracklet


def test_mover_missing_from_one_frame_is_still_linked():
    frames, truth = _night([(0.0, 0.0, 120.0, 40.0)], drop={(0, 2)})
    found = L.find_tracklets(frames, CFG)
    assert any(set(r["candidate_ids"]) == set(truth[0]) and r["n"] == 4 for r in found)


def test_too_fast_and_too_slow_objects_are_not_linked():
    fast, _ = _night([(0.0, 0.0, 2.5 * 150, 0.0)], n_noise=0)
    slow, _ = _night([(0.0, 0.0, 0.01 * 150, 0.0)], n_noise=0)
    assert L.find_tracklets(fast, CFG) == [] and L.find_tracklets(slow, CFG) == []


def test_stationary_sources_are_flagged_and_movers_are_not():
    frames, truth = _night([(0.0, 0.0, 150.0, 0.0)], n_noise=0, stationary=[(500.0, 500.0)])
    flags = L.stationary_flags(frames, r_stat_arcsec=1.5, v_min_deg_day=0.05)
    # only frames >= r_stat / v_min = 0.2 h apart can PROVE stationarity (here the first and last,
    # 0.233 h); the source's detections in between are then flagged too; the mover never is
    assert [fl.tolist() for fl in flags] == [[False, True]] * 5
    short = [f for f in frames[:4]]      # 0.175 h: nothing can be proven stationary
    assert not any(fl.any() for fl in L.stationary_flags(short, 1.5, 0.05))


def test_each_detection_is_used_by_at_most_one_tracklet():
    frames, truth = _night([(0.0, 0.0, 150.0, 0.0), (0.0, 3.0, 150.0, 0.0)], n_noise=0)  # two close parallel movers
    found = L.find_tracklets(frames, CFG)
    used = [c for r in found for c in r["candidate_ids"]]
    assert len(used) == len(set(used))
    assert sorted(map(sorted, (r["candidate_ids"] for r in found))) == sorted(map(sorted, truth.values()))


def test_different_filter_frames_of_one_night_link_and_same_epoch_frames_never_pair():
    epochs = np.array([59218.08, 59218.08, 59218.09, 59218.10])   # two quadrants at one epoch
    frames, truth = _night([(0.0, 0.0, 150.0, 0.0)], n_noise=0, epochs=epochs)   # mover in both quadrants
    found = L.find_tracklets(frames, CFG)
    assert len(found) == 1 and found[0]["n"] == 3
    assert len({frames[k].epoch_mjd for k in found[0]["frame_index"]}) == 3


def test_tangent_plane_is_wrap_safe_and_in_arcsec():
    xy = L.tangent_plane(np.array([359.99, 0.01]), np.array([0.0, 0.0]), *L.plane_centre(np.array([359.99, 0.01]), np.array([0.0, 0.0])))
    assert xy[1, 0] - xy[0, 0] == pytest.approx(72.0, rel=1e-4)


def test_inverse_tangent_plane_round_trips():
    ra = np.array([10.0, 10.3, 9.6, 359.9]); dec = np.array([-3.0, -2.5, -3.4, 0.2])
    for r0, d0, rr, dd in [(10.0, -3.0, ra[:3], dec[:3]), (0.0, 0.0, ra[3:], dec[3:])]:
        back_ra, back_dec = L.from_tangent_plane(L.tangent_plane(rr, dd, r0, d0), r0, d0)
        assert np.allclose(back_dec, dd, atol=1e-9) and np.allclose((back_ra - rr + 180) % 360 - 180, 0, atol=1e-9)
