from pathlib import Path

import h5py
import numpy as np
from tf_keras.models import model_from_json
from tf_keras.src.saving.legacy import hdf5_format

from transient_finder.config import REPO_ROOT

MODEL_DIR = REPO_ROOT / "models" / "braai"


def load_model(model_dir: Path = MODEL_DIR):
    """Confirmed loading recipe (docs/plan Phase 5, models/braai/README.md): the old
    Keras-2.2.4-era HDF5/JSON format needs tf-keras's legacy hdf5_format loader specifically —
    plain model.load_weights() fails on this flat layout even under tf-keras."""
    with open(model_dir / "d6_m7.architecture.json") as f:
        model = model_from_json(f.read())
    if (model_dir / "weights.h5").exists():          # a fine-tuned model saved by finetune.save_model (H4)
        model.load_weights(str(model_dir / "weights.h5"))
        return model
    with h5py.File(model_dir / "d6_m7.weights.h5", "r") as f:
        hdf5_format.load_weights_from_hdf5_group(f, model)
    return model


def score_cutouts(model, triplets: np.ndarray) -> np.ndarray:
    """triplets: (N, 63, 63, 3) array. Returns (N,) real/bogus scores in [0, 1]. Batched per the
    research doc's design (256-1024 per batch), not one-by-one."""
    predictions = model.predict(triplets, batch_size=256, verbose=0)
    return predictions.flatten()
