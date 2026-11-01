"""H4 training pipeline on a tiny dataset: the real braai model trains for an epoch on our triplet
format, is saved, and reloads to identical predictions (the saved model is usable)."""
import numpy as np

from transient_finder.classification import finetune as F
from transient_finder.classification.braai_client import load_model, score_cutouts


def test_finetune_save_and_reload_gives_identical_scores(tmp_path):
    import tf_keras
    rng = np.random.default_rng(0)
    X = rng.normal(0, 0.01, (16, 63, 63, 3)).astype(np.float32)
    X[:8, 29:34, 29:34, :] += 0.2          # 'real': a point source in the centre of every channel
    y = np.r_[np.ones(8), np.zeros(8)].astype(np.float32)
    model = load_model()
    before = score_cutouts(model, X)
    model.compile(optimizer=tf_keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    model.fit(X, y, epochs=2, batch_size=8, verbose=0)
    after = score_cutouts(model, X)
    assert not np.allclose(before, after)                     # it actually trained
    F.save_model(model, tmp_path / "v0", {"note": "test"})
    reloaded = load_model(tmp_path / "v0")
    assert np.allclose(score_cutouts(reloaded, X), after, atol=1e-6)
    assert (tmp_path / "v0" / "metrics.json").exists()
