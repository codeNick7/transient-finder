from tf_keras.models import model_from_json
from tf_keras.src.saving.legacy import hdf5_format
import h5py, json

with open("meercrab/meerCRAB_model/NET3_threshold_9_NRD.json") as f:
    arch = f.read()

model = model_from_json(arch)
with h5py.File("meercrab/meerCRAB_model/NET3_threshold_9_NRD.h5", "r") as f:
    hdf5_format.load_weights_from_hdf5_group(f, model)
model.summary()
