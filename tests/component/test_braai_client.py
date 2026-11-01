import numpy as np

from transient_finder.classification.braai_client import load_model, score_cutouts


def test_load_model_and_score_synthetic_triplet():
    # Ports experiments/braai_test/load_test.py's sanity check into a real test now that the
    # model lives at its permanent location (models/braai/).
    model = load_model()
    assert model.count_params() == 312081  # VGG6, confirmed in docs/research §3a

    triplets = np.random.rand(4, 63, 63, 3).astype(np.float32)
    scores = score_cutouts(model, triplets)

    assert scores.shape == (4,)
    assert np.all((scores >= 0.0) & (scores <= 1.0))
