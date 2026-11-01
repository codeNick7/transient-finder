"""Classical false-positive filters (amendment H1): thresholds over the stored metrics
(metrics.py). Each filter can be switched off in config; each failing filter is reported by name
so H2 can measure what every filter removes - and which real objects it would lose.

Threshold sources (config `filtering:`):
- ZTF-documented (Explanatory Supplement §9 alert cuts): min_snr 5, max_nbad 4, max_fwhm_px 7,
  max_elong 1.6. ZTF REJECTS elongated sources; here an otherwise-clean elongated source is a
  trail candidate for H5 (fast movers such as 2024 YR4 are trails), never rejected for shape.
- SExtractor FLAGS (manual): 4 saturated, 8 truncated, 16/32 aperture/isophotal data corrupted,
  64/128 memory overflow; 1 (neighbours) and 2 (deblended) are NOT rejected - real asteroids pass
  near stars.
- Project values with no published number are calibrated by fake-source injection into our real
  difference images (scripts/calibrate_filters.py) and are None (filter inactive) until then.
"""
FILTER_NAMES = ("edge", "bad_pixels", "sextractor_flags", "low_snr", "cosmic_ray", "satellite_mask",
                "satellite_streak", "dipole", "too_sharp", "bright_star", "psf_shape")
ZTF_MASK_SATELLITE_BIT = 0


def bright_star_radius(g_mag: float | None, radii: list[list[float]] | None) -> float:
    """Exclusion radius (arcsec) around a star of magnitude G from the config table
    [[g_max, radius_arcsec], ...]: the radius of the first row with G <= g_max (rows sorted
    brightest first). 0 = no exclusion zone."""
    if g_mag is None or not radii:
        return 0.0
    for g_max, radius in sorted(radii):
        if g_mag <= g_max:
            return float(radius)
    return 0.0


def evaluate(metrics: dict, flags: int, cfg: dict) -> tuple[list[str], bool]:
    """(failing filter names, trail_candidate) for one candidate. A NULL metric (product not
    available) never rejects - it is reported by H2 as 'not evaluated', not as passed."""
    enabled = set(cfg.get("enabled", FILTER_NAMES))
    on = lambda name: name in enabled
    reasons = []
    if on("edge") and metrics["mindedge"] < cfg["edge_margin_px"]:
        reasons.append("edge")
    if on("bad_pixels") and metrics["nbad"] > cfg["max_nbad"]:
        reasons.append("bad_pixels")
    if on("sextractor_flags") and int(flags) & int(cfg["sextractor_reject_flags"]):
        reasons.append("sextractor_flags")
    if on("low_snr") and metrics["snr"] < cfg["min_snr"]:
        reasons.append("low_snr")
    if on("cosmic_ray") and metrics["n_cr"] is not None and metrics["n_cr"] > cfg["max_cr_pixels"]:
        reasons.append("cosmic_ray")
    if on("satellite_mask") and metrics["mask_or"] is not None and metrics["mask_or"] & (1 << ZTF_MASK_SATELLITE_BIT):
        reasons.append("satellite_mask")
    # section S4: on a detected satellite/aircraft/meteor streak (ours or ZTF's mask, full length)
    if on("satellite_streak") and metrics.get("on_streak") == 1:
        reasons.append("satellite_streak")
    if on("dipole") and ((cfg.get("min_sumrat") is not None and metrics["sumrat"] < cfg["min_sumrat"])
                         or (cfg.get("max_nneg") is not None and metrics["nneg"] > cfg["max_nneg"])):
        reasons.append("dipole")
    if on("too_sharp") and cfg.get("min_fwhm_ratio") is not None and metrics["fwhm_ratio"] < cfg["min_fwhm_ratio"]:
        reasons.append("too_sharp")
    g, sep = metrics.get("bright_star_g"), metrics.get("bright_star_sep_arcsec")
    if on("bright_star") and g is not None and sep is not None and sep < bright_star_radius(g, cfg.get("bright_star_radii")):
        reasons.append("bright_star")

    trail = False
    if on("psf_shape") and (metrics["elong"] > cfg["max_elong"] or metrics["fwhm"] > cfg["max_fwhm_px"]):
        # A trail is long but only PSF-wide. Genuine point sources are elongated too in some frames
        # (injection: 6.7-9.5% have elong > 1.6), with a short moment length: below
        # min_trail_len_seeing they stay POINT sources (if not too large), above it they are trails.
        max_b, min_len = cfg.get("max_trail_b_ratio"), cfg.get("min_trail_len_seeing")
        psf_wide = max_b is None or metrics["b_ratio"] <= max_b
        long_enough = min_len is None or (metrics.get("trail_len_ratio") or 0.0) >= min_len
        if reasons or not psf_wide:
            reasons.append("psf_shape")
        elif long_enough:
            trail = True
        elif metrics["fwhm"] > cfg["max_fwhm_px"]:
            reasons.append("psf_shape")
    return reasons, trail
