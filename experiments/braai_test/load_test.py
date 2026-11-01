import os
import json
import numpy as np
from tf_keras.models import model_from_json
from tf_keras.src.saving.legacy import hdf5_format
import h5py

path = os.path.join(os.path.dirname(__file__), "models")

with open(os.path.join(path, "d6_m7.architecture.json"), "r") as f:
    arch = f.read()

model = model_from_json(arch)
with h5py.File(os.path.join(path, "d6_m7.weights.h5"), "r") as f:
    hdf5_format.load_weights_from_hdf5_group(f, model)
model.summary()

# sanity inference on random noise, shape (1, 63, 63, 3)
x = np.random.rand(1, 63, 63, 3).astype(np.float32)
pred = model.predict(x, verbose=0)
print("prediction on random noise:", pred)
