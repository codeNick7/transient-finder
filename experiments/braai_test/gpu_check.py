import tensorflow as tf
import time
import numpy as np

print("TF version:", tf.__version__)
print("GPUs visible:", tf.config.list_physical_devices('GPU'))

from tf_keras.models import model_from_json
from tf_keras.src.saving.legacy import hdf5_format
import h5py, os

path = os.path.join(os.path.dirname(__file__), "models")
with open(os.path.join(path, "d6_m7.architecture.json")) as f:
    arch = f.read()
model = model_from_json(arch)
with h5py.File(os.path.join(path, "d6_m7.weights.h5"), "r") as f:
    hdf5_format.load_weights_from_hdf5_group(f, model)

batch = np.random.rand(1024, 63, 63, 3).astype(np.float32)

# warm-up
_ = model.predict(batch, verbose=0, batch_size=256)

start = time.time()
for _ in range(5):
    _ = model.predict(batch, verbose=0, batch_size=256)
elapsed = time.time() - start
print(f"5 batches of 1024 cutouts: {elapsed:.3f}s total, {elapsed/5/1024*1000:.3f} ms/cutout")
