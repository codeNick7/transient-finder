"""H1 filter rules: one case per filter, a clean point source that must survive, and the trail
routing (a trail is never rejected for its shape - 2024 YR4 is a trail)."""
import pytest

from transient_finder.filtering import filters

CFG = {"enabled": list(filters.FILTER_NAMES), "min_snr": 5.0, "max_nbad": 4, "max_fwhm_px": 7.0,
       "max_elong": 1.6, "sextractor_reject_flags": 252, "edge_margin_px": 15, "max_cr_pixels": 0,
       "min_sumrat": 0.5, "max_nneg": 8, "min_fwhm_ratio": 0.5, "max_trail_b_ratio": 1.6,
       "bright_star_radii": [[10.0, 60.0], [13.0, 20.0]], "min_trail_len_seeing": 2.5}
CLEAN = {"nbad": 0, "nneg": 1, "sumrat": 0.98, "snr": 30.0, "elong": 1.1, "fwhm": 3.5, "fwhm_ratio": 1.0,
         "b_ratio": 1.0, "trail_len_ratio": 0.5, "mindedge": 500.0, "mask_or": 2, "n_cr": 0, "bright_star_g": None,
         "bright_star_sep_arcsec": None}


def ev(flags=0, cfg=CFG, **changes):
    return filters.evaluate({**CLEAN, **changes}, flags, cfg)


def test_clean_point_source_survives_every_filter():
    assert ev() == ([], False)


@pytest.mark.parametrize("changes, flags, reason", [
    ({"mindedge": 14.9}, 0, "edge"),
    ({"nbad": 5}, 0, "bad_pixels"),
    ({}, 4, "sextractor_flags"),          # saturated
    ({}, 8, "sextractor_flags"),          # truncated
    ({"snr": 4.99}, 0, "low_snr"),
    ({"n_cr": 1}, 0, "cosmic_ray"),
    ({"mask_or": 1 | 2}, 0, "satellite_mask"),
    ({"on_streak": 1}, 0, "satellite_streak"),
    ({"sumrat": 0.1}, 0, "dipole"),
    ({"nneg": 9}, 0, "dipole"),
    ({"fwhm_ratio": 0.3}, 0, "too_sharp"),
    ({"bright_star_g": 9.0, "bright_star_sep_arcsec": 59.0}, 0, "bright_star"),
])
def test_each_filter_rejects_its_own_artifact_by_name(changes, flags, reason):
    assert ev(flags, **changes)[0] == [reason]


def test_boundaries_match_ztf_inequalities():
    assert ev(nbad=4)[0] == [] and ev(snr=5.0)[0] == []            # nbad <= 4, S/N >= 5 pass
    assert ev(mindedge=15.0)[0] == []
    assert ev(elong=1.6) == ([], False) and ev(fwhm=7.0) == ([], False)


def test_neighbour_and_deblend_flags_are_not_rejected():
    assert ev(flags=1 | 2)[0] == []


def test_bright_star_radius_depends_on_magnitude():
    assert ev(bright_star_g=12.0, bright_star_sep_arcsec=30.0)[0] == []          # G 12 -> 20"
    assert ev(bright_star_g=12.0, bright_star_sep_arcsec=19.0)[0] == ["bright_star"]
    assert ev(bright_star_g=15.0, bright_star_sep_arcsec=1.0)[0] == []           # no zone
    assert filters.bright_star_radius(10.0, CFG["bright_star_radii"]) == 60.0
    assert filters.bright_star_radius(None, CFG["bright_star_radii"]) == 0.0


def test_clean_elongated_psf_wide_source_is_a_trail_not_a_rejection():
    # real 2024 YR4 (job 29): FWHM 10.4 px, elong 2.08, b_ratio 0.98, trail length 2.80 x seeing
    assert ev(elong=2.08, fwhm=10.4, b_ratio=0.98, trail_len_ratio=2.80) == ([], True)


def test_short_elongated_psf_wide_source_is_a_point_not_a_trail_nor_a_rejection():
    # injection: 6.7-9.5% of GENUINE point sources have elong > 1.6 (ZTF's cut would reject them)
    assert ev(elong=1.9, fwhm=4.0, b_ratio=1.0, trail_len_ratio=1.2) == ([], False)
    assert ev(elong=1.9, fwhm=8.0, b_ratio=1.0, trail_len_ratio=1.2) == (["psf_shape"], False)   # large blob


def test_elongated_but_diffuse_or_dirty_source_is_rejected_for_shape():
    assert ev(elong=4.0, fwhm=10.4, b_ratio=3.0, trail_len_ratio=4.0) == (["psf_shape"], False)       # too wide
    assert ev(elong=4.0, nbad=9) == (["bad_pixels", "psf_shape"], False)


def test_uncalibrated_thresholds_are_inactive_and_null_metrics_never_reject():
    cfg = {**CFG, "min_sumrat": None, "max_nneg": None, "min_fwhm_ratio": None, "max_trail_b_ratio": None,
           "bright_star_radii": None, "min_trail_len_seeing": None}
    assert ev(cfg=cfg, sumrat=-1.0, nneg=25, fwhm_ratio=0.1, bright_star_g=5.0, bright_star_sep_arcsec=1.0)[0] == []
    assert ev(cfg=cfg, elong=5.0, b_ratio=9.0) == ([], True)
    assert ev(n_cr=None, mask_or=None)[0] == []


def test_disabled_filter_does_not_reject():
    cfg = {**CFG, "enabled": [n for n in filters.FILTER_NAMES if n != "low_snr"]}
    assert ev(cfg=cfg, snr=1.0)[0] == []
