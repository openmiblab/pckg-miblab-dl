# Patchwork

Patchwork is a Python/TensorFlow library for hierarchical, patch-based convolutional
neural networks, primarily for medical image segmentation in 2D and 3D. It samples
images at multiple scales, passes predictions and features from coarse levels to
finer levels, and stitches patch predictions back into a full image. This lets a
network combine a large field of view with local detail.

The library includes configurable U-Net blocks, NIfTI data loading, patch sampling,
augmentation, intermediate supervision, training, and model saving/loading. It also
contains experimental classification and registration code.

## Installation

Install from this repository in an isolated environment. The examples below were
checked with Python 3.9 and the repository's pinned TensorFlow 2.12.0.

```bash
git clone https://bitbucket.org/reisert/patchwork.git
cd patchwork
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt scipy
python -m pip install -e .
```

SciPy supports the NIfTI resampling utilities. `requirements.txt` also installs
`connected-components-3d`, used for optional connected-component postprocessing.

Check the installation:

```bash
python -c "import tensorflow as tf, patchwork; print('TensorFlow:', tf.__version__); print('Patchwork:', patchwork.__file__)"
```

The examples work on CPU. To select a GPU, set `CUDA_VISIBLE_DEVICES=0` before
starting Python; GPU execution requires a CUDA/cuDNN installation compatible with
TensorFlow 2.12.0. Use `CUDA_VISIBLE_DEVICES=-1` to run on CPU.

## Load a model and predict a NIfTI image

Run all examples from the repository root so the relative sample paths resolve.
The repository includes two 2D images and their label maps in `tests/`. No pretrained
model weights are included. This example requires a saved model; use your own
checkpoint or create `models/demo2d` with the training example below. Keep the
model's `.json` file and `.weights/` directory together.

Save this as `predict_2d.py`:

```python
import patchwork

options = {
    "num_chunks": 5,             # number of repeated applications
    "repetitions": 16,           # number of patches at the coarsest level per application
    "scale_to_original": False,  # keep the model's output grid
    "branch_factor": 2,          # number of children per patch at the next level
    "lazyEval": None,            # keep all patches; no lazy evaluation
}

model = patchwork.PatchWorkModel.load("models/demo2d")
nifti, prediction = model.apply_on_nifti(
    "tests/example2d_b.nii.gz",
    "models/example2d_prediction.nii.gz",
    out_typ="float32",
    generate_type="random",
    **options,
)
print("Prediction shape:", prediction.shape)
```

```bash
CUDA_VISIBLE_DEVICES=-1 python predict_2d.py
```

This writes a NIfTI with one probability channel per label. Each of the five
applications draws 16 patches at the coarsest level, with two children per patch
at each finer level. Predictions from the applications are accumulated and averaged
where patches overlap. Increase `num_chunks` or `repetitions` to improve coverage.

`scale_to_original=False` keeps the output grid defined by the model's patching
scheme, which can differ from the input image matrix. Set it to `True` to resize
predictions to the input matrix. `lazyEval=None` disables patch pruning; a numeric
fraction can enable lazy evaluation and control the fraction of patches retained.

For tensors already in memory, use `model.apply_full(image, resolution=resolution,
generate_type="random", **options)` with the same dictionary. It returns spatial
predictions without the input batch dimension. When `scale_to_original=True`,
singleton dimensions, including a single label channel, are squeezed.

## Train a small 2D segmentation model

Save the following as `demo_2d.py`. It loads one bundled image, creates a two-level
Patchwork model, runs a short training iteration, and saves the model. The label
image contains 15 channels, so the number of output labels is taken from the data.

```python
from pathlib import Path
import tensorflow as tf
import patchwork

tf.keras.utils.set_random_seed(42)

trainset, labelset, resolutions, subjects = patchwork.load_data_structured(
    contrasts=[{"sample": "tests/example2d.nii.gz"}],
    labels=[{"sample": "tests/example2d_label.nii.gz"}],
    subjects=["sample"],
    nD=2,
    threshold=0.5,
)

cropper = patchwork.CropGenerator(
    ndim=2,
    depth=2,
    scheme={
        "patch_size": [32, 32],
        "destvox_rel": [1, 1],
        "fov_rel": [0.9, 0.9],
    },
    normalize_input="mean",
)

model = patchwork.PatchWorkModel(
    cropper,
    blockCreator=lambda level, outK, input_shape: patchwork.customLayers.createUnet_v2(
        depth=2, outK=outK, nD=2, input_shape=input_shape, feature_dim=[4, 8]
    ),
    num_labels=labelset[0].shape[-1],
    intermediate_out=4,
    intermediate_loss=True,
    finalBlock=tf.keras.layers.Activation("sigmoid"),
)

# Build the network before training so its trainable variables exist.
model.apply_full(
    trainset[0], resolution=resolutions[0], generate_type="random", repetitions=4
)

model.train(
    trainset, labelset, resolutions=resolutions,
    num_patches=8, epochs=1, num_its=1, batch_size=4, traintype="random",
    showplot=False, autosave=False, parallel=False,
)

Path("models").mkdir(exist_ok=True)
model.save("models/demo2d")
```

Run it:

```bash
CUDA_VISIBLE_DEVICES=-1 python demo_2d.py
```

This is a small workflow check; one iteration on one image is insufficient for a
useful segmentation model. Increase `num_patches`, `epochs`, and `num_its`, and add
training and validation subjects for a real experiment.

Saving after training creates `models/demo2d.json` and TensorFlow checkpoint files
under `models/demo2d.weights/`. Keep both together and pass the base path
`models/demo2d` when loading.

## Run a 3D model on a synthetic volume

Save this as `demo_3d.py`. It runs a forward pass without training or external data;
its randomly initialized output only demonstrates the 3D interface.

```python
import tensorflow as tf
import patchwork

tf.keras.utils.set_random_seed(42)
volume = tf.random.uniform([1, 32, 32, 32, 1])

options = {
    "num_chunks": 5,
    "repetitions": 16,
    "scale_to_original": False,
    "branch_factor": 2,
    "lazyEval": None,
}

cropper = patchwork.CropGenerator(
    ndim=3,
    depth=2,
    scheme={
        "patch_size": [16, 16, 16],
        "destvox_rel": [1, 1, 1],
        "fov_rel": [1, 1, 1],
    },
)
model = patchwork.PatchWorkModel(
    cropper,
    blockCreator=lambda level, outK, input_shape: patchwork.customLayers.createUnet_v2(
        depth=2, outK=outK, nD=3, input_shape=input_shape, feature_dim=[4, 8]
    ),
    num_labels=1,
    intermediate_out=4,
    finalBlock=tf.keras.layers.Activation("sigmoid"),
)
prediction = model.apply_full(
    volume, resolution=[1.0, 1.0, 1.0],
    generate_type="random", **options,
)
print("Prediction shape:", prediction.shape)
```

```bash
CUDA_VISIBLE_DEVICES=-1 python demo_3d.py
```

The output uses the model's grid and keeps the single label channel. For real
volumes, load NIfTI files using
`load_data_structured(..., nD=3)` and train with matching label images as in the
2D example. `tests/t1.nii` is a bundled 3D input image; a corresponding training
label volume is not included.

## Use your own data

`load_data_structured` takes a list of dictionaries for input contrasts and another
list for labels. Each dictionary maps the same subject IDs to NIfTI paths. For
example, two input contrasts and one label image per subject:

```python
contrasts = [
    {"subject1": "data/subject1/t1.nii.gz", "subject2": "data/subject2/t1.nii.gz"},
    {"subject1": "data/subject1/flair.nii.gz", "subject2": "data/subject2/flair.nii.gz"},
]
labels = [
    {"subject1": "data/subject1/mask.nii.gz", "subject2": "data/subject2/mask.nii.gz"},
]
```

Pass these along with `subjects=["subject1", "subject2"]` and the appropriate
`nD`. The loader returns lists of image tensors, label tensors, resolution metadata,
and the loaded subject names. Tensor layouts are `[batch, height, width, channels]`
for 2D and `[batch, x, y, z, channels]` for 3D. The bundled 2D NIfTI files use a
singleton third spatial dimension. For integer class maps, use
`one_hot_index_list=[1, 2, ...]` to select the class IDs to turn into label channels.

Key settings:

| Setting | Meaning |
| --- | --- |
| `CropGenerator.depth` | Number of coarse-to-fine Patchwork levels. |
| `scheme.patch_size` | Patch dimensions in pixels/voxels at each level. |
| `scheme.destvox_rel` / `destvox_mm` | Finest-level voxel spacing, relative to the input or in millimeters; choose one. |
| `scheme.fov_rel` / `fov_mm` | Coarsest-level field of view, relative to the image extent or in millimeters; choose one. |
| `createUnet_v2(depth=...)` | Depth of each U-Net block, independent of the number of Patchwork levels. |
| `intermediate_out` | Extra feature channels passed between levels. |
| `intermediate_loss` | Supervise intermediate levels as well as the final level. |
| `num_patches`, `epochs`, `num_its` | Training patches per image, epochs per sampled set, and sampling/training iterations. |
| `valid_ids` | Indices of held-out images in the loaded lists, passed to `model.train`. |

## Repository contents

- [`patchwork/model.py`](patchwork/model.py): model, training, inference, and serialization.
- [`patchwork/crop_generator.py`](patchwork/crop_generator.py): multiscale patch sampling and stitching.
- [`patchwork/customLayers.py`](patchwork/customLayers.py): network blocks, custom layers, and losses.
- [`patchwork/improc_utils.py`](patchwork/improc_utils.py): NIfTI loading and image utilities.
- [`patchwork/Augmenter.py`](patchwork/Augmenter.py): augmentation helpers.
- [`tests/`](tests/): sample images, exploratory scripts, and a notebook.

The older scripts in `tests/` contain legacy imports such as `patchwork2` or
`patchwork_master.patchwork`, machine-specific paths, and experimental settings.
Use the examples above to get started; adapt those scripts before running them.

## License

MIT License. See [`license.txt`](license.txt). Author: Marco Reisert.
