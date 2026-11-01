import numpy as np
import astropy.units as u
from astropy.table import Table
from find_asteroids.cpu_impl import projected_bounds
from find_asteroids.directions import SearchDirections
from find_asteroids.postprocess import gather, refine
from find_asteroids.search import search

# Matches find_asteroids.main's default when no per-image PSF table is supplied.
DEFAULT_PSF_SCALING = 1 * u.arcsec

# Peak bytes allocated per velocity-grid point while SearchDirections.b is first computed.
# Measured with tracemalloc on three small grids (8e4, 2.5e5, 5.2e5 points): 99.8-99.9 B/point
# every time (meshgrids, vstack, Quantity copy, speed/angle arrays, rolled copies). 128 adds a
# margin over that measurement.
DIRECTION_GRID_BYTES_PER_POINT = 128


def estimate_direction_grid_gib(velocity_max: u.Quantity, dt: u.Quantity, dx: u.Quantity) -> float:
    """Peak memory (GiB) that SearchDirections.b will allocate, computed arithmetically WITHOUT
    touching .b. Real incident (2026-10-30): .b builds the FULL square velocity grid of side
    ceil(2*v_max*dt/dx + 1) before any speed/angle mask is applied, and estimate_hough_bytes()
    reads .b — so the Hough gate itself could allocate hundreds of GB before refusing
    (v_max=5 deg/day, dt=2 d, dx=0.5" -> 2.07e10 grid points). This check must run first."""
    half = (velocity_max * dt / dx).to(u.dimensionless_unscaled).value
    n = int(np.ceil(2 * half + 1))  # == len(np.arange(-half, half + 1, 1)), as in SearchDirections.b
    return n * n * DIRECTION_GRID_BYTES_PER_POINT / 1024**3


def _normalize_angle_range(angle_range: tuple[u.Quantity, u.Quantity]) -> tuple[u.Quantity, u.Quantity]:
    """find_asteroids.directions.SearchDirections normalizes angles into [-180, 180) deg via
    modulo. A literal full-circle request like [0, 360] deg has both ends map to the SAME
    normalized angle (0 == 360 mod 360), which silently collapses the search window to zero
    width -> zero search directions -> link_tracklets finds nothing, with no error raised.
    Confirmed live (docs/plan Phase 3): [0, 360] deg gave directions.b.shape == (0, 2).
    Clamp any >=360deg span to just under a full circle so SearchDirections' own wraparound
    branch (angle_range[1] < angle_range[0]) takes over correctly instead of collapsing."""
    lo, hi = angle_range
    if (hi - lo) >= 360 * u.deg:
        hi = lo + 359.9 * u.deg
    return lo, hi


def estimate_hough_bytes(X: np.ndarray, directions: SearchDirections, dx: u.Quantity, reference_time: float) -> float:
    """Analytically compute the Hough array's memory footprint (GiB) WITHOUT allocating it —
    the exact logic from experiments/find_asteroids_test/size_check.py, now real code. This is
    the mandatory pre-flight check (docs/plan Phase 3 #1 risk: a real OOM-killed run during
    research, 17,124 GiB array from a parameter choice that looked reasonable at a glance)."""
    x_min, x_max, y_min, y_max = projected_bounds(X, directions.b, reference_time)
    num_dir = directions.b.shape[0]
    _dx = dx.to(u.deg).value
    num_x = int((x_max - x_min) / _dx + 1)
    num_y = int((y_max - y_min) / _dx + 1)
    total_elements = num_dir * num_x * num_y
    return (total_elements * 4) / 1024**3  # uint32 hough array


def link_tracklets(
    catalog: Table,
    ids: np.ndarray,
    velocity_range: tuple[u.Quantity, u.Quantity],
    angle_range: tuple[u.Quantity, u.Quantity],
    dx: u.Quantity,
    num_results: int,
    *,
    max_ram_gb: float,
    refine_iterations: int = 1,
) -> list[dict]:
    """Link candidates across nights into tracklets. ids must be aligned 1:1 with catalog's row
    order (the find_asteroids library only deals in bare ra/dec/time arrays, so this is how we
    map a recovered cluster's points back to real candidates.id values)."""
    X = np.array([catalog["ra"], catalog["dec"], catalog["time"]]).T
    reference_epoch = X[:, 2].min() * u.day
    dt = (X[:, 2].max() - X[:, 2].min()) * u.day

    angle_range = _normalize_angle_range(angle_range)

    grid_gb = estimate_direction_grid_gib(max(velocity_range), dt, dx)
    if grid_gb > max_ram_gb:
        raise MemoryError(
            f"velocity-direction grid would need {grid_gb:.3f} GiB (> max_ram_gb={max_ram_gb}) "
            "— refusing before SearchDirections.b is built (docs/plan amendment A0.6)"
        )
    directions = SearchDirections(list(velocity_range), list(angle_range), dx, dt)

    estimated_gb = estimate_hough_bytes(X, directions, dx, reference_epoch.value)
    if estimated_gb > max_ram_gb:
        raise MemoryError(
            f"estimated Hough array size {estimated_gb:.3f} GiB exceeds max_ram_gb={max_ram_gb} "
            "— refusing to run find_asteroids.search() (docs/plan Phase 3 mandatory gate)"
        )

    results, results_points = search(
        X, directions, dx, reference_epoch.value, num_results=num_results, gpu=False
    )

    tracklets = []
    for result, points in zip(results, results_points):
        _points = points
        mcdr = None
        gathered_mask = None
        for _ in range(refine_iterations):
            mcdr = refine(_points)
            if mcdr is None:
                break
            gathered_mask = gather(mcdr, X[:, 0], X[:, 1], X[:, 2], dx.to(u.deg).value)
            _points = X[gathered_mask]
        if mcdr is None or gathered_mask is None:
            continue

        def _confidence(n_psf: float) -> int:
            threshold = n_psf * DEFAULT_PSF_SCALING.to(u.deg).value
            return int(gather(mcdr, X[:, 0], X[:, 1], X[:, 2], threshold).sum())

        reference_sky_pos = mcdr.predict(np.atleast_2d([reference_epoch.value]))
        tracklets.append(
            {
                "vra": float(mcdr.beta[0, 0]),
                "vdec": float(mcdr.beta[0, 1]),
                "ra_0": float(mcdr.alpha[0]),
                "dec_0": float(mcdr.alpha[1]),
                "ra_ref": float(reference_sky_pos[0][0]),
                "dec_ref": float(reference_sky_pos[0][1]),
                "tref": float(reference_epoch.value),
                "tmin": float(points[:, 2].min()),
                "tmax": float(points[:, 2].max()),
                "sigma_vra": float(mcdr.sigma_e[0, 0] ** 0.5),
                "sigma_vdec": float(mcdr.sigma_e[1, 1] ** 0.5),
                "n": int(result[3]),
                "n1": _confidence(1),
                "n2": _confidence(2),
                "n5": _confidence(5),
                "n10": _confidence(10),
                "candidate_ids": ids[gathered_mask].tolist(),
            }
        )
    return tracklets
