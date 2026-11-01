# braai — ZTF real/bogus classifier (primary CNN, per docs/research §3a)

Source: github.com/dmitryduev/braai (Duev et al. 2019, MNRAS 489, 3582), MIT-licensed.
`d6_m7` is the version deployed in ZTF production as of June 2019.

## Loading recipe (confirmed working, see transient_finder/classification/braai_client.py)

These weights are Keras-2.2.4-era HDF5/JSON, incompatible with modern Keras 3 (bundled with
TensorFlow 2.20+). Load via the `tf-keras` legacy-Keras-2 compat shim:

```python
from tf_keras.models import model_from_json
from tf_keras.src.saving.legacy import hdf5_format
import h5py

with open("d6_m7.architecture.json") as f:
    model = model_from_json(f.read())
with h5py.File("d6_m7.weights.h5", "r") as f:
    hdf5_format.load_weights_from_hdf5_group(f, model)
```

Plain `model.load_weights()` fails on this old flat HDF5 layout even under `tf-keras` — must use
`hdf5_format.load_weights_from_hdf5_group()` specifically.

## Input preprocessing (confirmed from the paper's own text, not assumed)

Duev et al. 2019, Methods section:
> "We perform independent L2-normalization of the epochal science, reference, and difference
> cutouts and stack them to form 63x63x3 triplets that are input into the model. Smaller
> examples are accordingly padded using a constant pixel value of 10⁻⁹."

- 63×63 pixel cutout per channel, centered on the candidate, at the native ~1″/pixel plate scale.
- Channel order: **(science, reference/template, difference)**.
- Each channel **independently** L2-normalized (divide by its own `sqrt(sum(x**2))`) — not a
  joint/global normalization across channels.
- Cutouts truncated by the CCD edge are padded with a constant `1e-9`, not zero.

See `transient_finder/classification/cutouts.py` for the implementation.
