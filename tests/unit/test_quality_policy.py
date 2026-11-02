"""Frame-quality policy (amendment A3.3 + user decisions 2026-10-31), using real INFOBITS values."""
import pytest

from transient_finder.quality import photometry_unreliable, quality_problems

REAL_JOB22 = 33554432        # yr4 zg 2024-12-28: bit 25 only
REAL_PHAETHON_0114 = 100663296  # Phaethon 2021-01-14: bits 25 + 26
REAL_JOB20 = 8               # yr4 zi 2025-01-04: bit 3 (seeing > 5"), seeing 5.43"


REAL_PHAETHON_JOB30 = 67108864  # Phaethon 2021-01-04 archive value: bit 26 alone


def q(infobits, seeing=2.0, maglim=20.0, allow=False, max_seeing=5.0, min_maglim=17.5, allow26=False):
    return quality_problems(infobits, seeing, maglim, max_seeing, min_maglim, allow, allow26)


def test_bit26_usable_for_astrometry_only_when_allowed_with_photometry_unreliable():
    # user decision 2026-10-31 ("keep both until we decide"); real archive values
    assert "undocumented bit(s) [26]" in q(REAL_PHAETHON_JOB30, allow=True)[0]
    assert q(REAL_PHAETHON_JOB30, allow26=True) == []
    assert q(REAL_PHAETHON_0114, allow=True, allow26=True) == []
    assert "25" in q(REAL_PHAETHON_0114, allow26=True)[0]          # bit 25 still needs its own flag
    assert photometry_unreliable(REAL_PHAETHON_JOB30)


def test_other_undocumented_bits_still_refused_when_bit26_is_allowed():
    problems = q((1 << 27) | REAL_PHAETHON_JOB30, allow=True, allow26=True)
    assert len(problems) == 1 and "undocumented bit(s) [27]" in problems[0]
    assert not photometry_unreliable(1 << 27)


def test_bit25_alone_rejected_by_default_but_usable_for_astrometry_when_allowed():
    assert q(REAL_JOB22) and "25" in q(REAL_JOB22)[0]
    assert q(REAL_JOB22, allow=True) == []
    assert photometry_unreliable(REAL_JOB22) and not photometry_unreliable(0)


def test_undocumented_bit_is_refused_even_when_bit25_is_allowed():
    problems = q(REAL_PHAETHON_0114, allow=True)
    assert len(problems) == 1 and "undocumented bit(s) [26]" in problems[0]


@pytest.mark.parametrize("bit", [2, 6, 7, 8, 10, 12, 20])
def test_ztf_fatal_bits_always_reject(bit):
    assert q(1 << bit, allow=True)


def test_ztf_thresholds_for_seeing_and_maglim():
    assert "seeing 5.43" in q(REAL_JOB20, seeing=5.43)[0]       # real job 20
    assert q(0, seeing=5.0) == [] and q(0, maglim=17.5) == []   # boundaries are inclusive-OK
    assert "MAGLIM 17.40" in q(0, maglim=17.4)[0]


def test_effective_infobits_combines_header_and_archive_real_disagreements():
    from astropy.io import fits
    from transient_finder.quality import effective_infobits, header_quality_problems
    h = fits.Header(); h["INFOBITS"], h["SEEING"], h["MAGLIM"] = 0, 3.4, 19.5      # real job 35 header
    assert effective_infobits(h, 33554432) == 33554432                              # archive says bit 25
    h2 = fits.Header(); h2["INFOBITS"], h2["SEEING"], h2["MAGLIM"] = 33554432, 2.2, 18.9  # real job 49 header
    cfg = {"max_seeing_arcsec": 5.0, "min_maglim": 17.5, "allow_bit25_for_astrometry": True}
    assert header_quality_problems(h2, cfg, None) == []                             # header alone: passes
    assert "undocumented bit(s) [26]" in header_quality_problems(h2, cfg, 100663296)[0]  # archive adds 26
    assert header_quality_problems(h2, {**cfg, "allow_bit26_for_astrometry": True}, 100663296) == []


def test_metadata_quality_problems_matches_the_policy_and_tolerates_missing_infobits():
    """One helper for IRSA search-metadata rows (seed_jobs and the re-validation scripts)."""
    from transient_finder.quality import metadata_quality_problems
    cfg = {"max_seeing_arcsec": 5.0, "min_maglim": 17.5, "allow_bit25_for_astrometry": True, "allow_bit26_for_astrometry": True}
    assert metadata_quality_problems({"infobits": ""}, cfg) == []                       # unknown here: header decides later
    assert metadata_quality_problems({"infobits": "0", "seeing": "2.1", "maglimit": "19.5"}, cfg) == []
    assert metadata_quality_problems({"infobits": "0", "seeing": "6.0", "maglimit": "19.5"}, cfg)       # too poor seeing
    assert metadata_quality_problems({"infobits": str(1 << 25), "seeing": "2", "maglimit": "19.5"}, cfg) == []
    assert metadata_quality_problems({"infobits": str(1 << 25), "seeing": "2", "maglimit": "19.5"},
                                     {**cfg, "allow_bit25_for_astrometry": False})
