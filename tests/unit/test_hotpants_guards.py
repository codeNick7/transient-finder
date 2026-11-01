"""HOTPANTS safety guards (amendment A4 incident 2026-10-31: 8 h hang on NaN template pixels)."""
import os
import time

import numpy as np
import pytest

from transient_finder.detection import hotpants


def test_invalid_template_pixels_are_masked_below_the_lower_valid_threshold():
    t = np.array([[1.0, np.nan], [np.inf, -np.inf]], dtype=np.float32)
    m = hotpants.mask_invalid_template_pixels(t)
    assert np.isfinite(m).all()
    assert m[0, 0] == 1.0
    assert (m[[0, 1, 1], [1, 0, 1]] < hotpants.TEMPLATE_LOWER_VALID).all()


def test_hotpants_is_killed_and_reported_after_its_timeout(tmp_path, monkeypatch):
    fake = tmp_path / "hotpants"
    fake.write_text("#!/bin/sh\nexec sleep 30\n")  # exec: the child IS sleep, so killing it ends it
    os.chmod(fake, 0o755)
    monkeypatch.setattr(hotpants, "HOTPANTS_BINARY", fake)
    t0 = time.time()
    with pytest.raises(RuntimeError, match="exceeded 1 s"):
        hotpants.run_hotpants(tmp_path / "s.fits", tmp_path / "t.fits", tmp_path / "d.fits",
                              science_gain=1, science_readnoise=1, science_saturate=1,
                              template_gain=1, template_readnoise=1, template_saturate=1, timeout_s=1)
    assert time.time() - t0 < 10


def test_difference_sanity_check_accepts_noise_like_and_rejects_garbage():
    rng = np.random.default_rng(0)
    science = rng.normal(600.0, 11.0, (300, 300))
    good = rng.normal(0.2, 4.0, (300, 300))            # real job 19: sigma 4.1 vs science 11.6
    good[:20, :] = hotpants.HOTPANTS_FILL_VALUE          # masked strip is ignored
    stats = hotpants.check_difference_image(good.astype(np.float32), science)
    assert stats["valid_fraction"] == pytest.approx(280 / 300)
    with pytest.raises(RuntimeError, match="sanity check"):
        hotpants.check_difference_image(rng.normal(0, 1.3e7, (300, 300)).astype(np.float32), science)
    half = rng.normal(0, 1.3e7, 45000)
    centred_garbage = np.concatenate([half, -half]).reshape(300, 300).astype(np.float32)  # median exactly 0
    with pytest.raises(RuntimeError, match="sanity check"):          # noise rule alone must catch it
        hotpants.check_difference_image(centred_garbage, science)
    with pytest.raises(RuntimeError, match="sanity check"):          # offset, not noise
        hotpants.check_difference_image(rng.normal(1000.0, 4.0, (300, 300)).astype(np.float32), science)
    with pytest.raises(RuntimeError, match="no valid pixels"):
        hotpants.check_difference_image(np.full((10, 10), hotpants.HOTPANTS_FILL_VALUE), science)
