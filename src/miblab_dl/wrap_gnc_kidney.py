"""

Requires patchwork: https://bitbucket.org/reisert/patchwork/src/master/

Cloned in utils

Setup:

1. In requirements file, removed tensorflow version, to avoid:
    ERROR: No matching distribution found for tensorflow==2.12.0
2. Idem in setup.py
    install_requires=['tensorflow', 'nibabel', 'numpy', 'matplotlib'],

3. pip install -r utils/patchwork/requirements.txt
4. pip install -e utils/patchwork

Changed import patchwork2.model -> import pathwork.model

In patchwork customLayers upgraded tolayer() to keras 3
add tf-keras to requirements
in customLayer and model: replace from tensorflow.keras import, to: from tf_keras import

upograde to numpy 2.0 - replace np.math.pow() in model line 996
"""
import os
from pathlib import Path
import tempfile
from typing import Optional, Sequence
import nibabel as nib
import numpy as np
import vreg
import miblab_data.storage as storage

import miblab_dl.utils.patchwork.patchwork.model as patchwork
from miblab_dl.cache import get_cache_dir


def gnc_kidney(
    input_array: np.ndarray,
    spacing: Optional[Sequence[float]] = None,
    affine: Optional[np.ndarray] = None,
    ref: str = "LPS+",
    weights_dir:str=None,
    threshold = 0.5,
) -> np.ndarray:
    """Thin wrapper for the kidney model derived by Kellner et al on 
    the German National Cohort data.

    Source: `Kellner et al 2024 <https://pmc.ncbi.nlm.nih.gov/articles/PMC11381199/>`_.

    Note: The model weights are not publicly available. Please contact the 
    authors of the original paper if you don't yet have access.

    Note: when the input array is **not** in the axial orientation, the affine 
    argument should be provided. The function will reslice the array to 
    axial before running through the model. The result is always returned 
    in the same orientation as the input_array.

    Args:
        input_array (np.ndarray): 3D MRI volume to be segmented.
        spacing (Sequence[float], optional): Voxel spacing ``(sx, sy, sz)`` in
            the x, y, and z directions. Ignored if ``affine`` is provided. If
            neither ``spacing`` nor ``affine`` is provided, isotropic voxels of
            size 1.0 are assumed. Defaults to ``None``.
        affine (np.ndarray, optional): 4x4 affine transformation matrix mapping
            voxel coordinates to world space. Defaults to ``None`` (constructed
            from ``spacing`` or a 4x4 identity matrix).
        ref (str, optional): Anatomical world coordinate system of ``input_array``
            and ``affine`` (e.g., ``'LPS+'``, ``'RAS+'``). Converted to ``'RAS+'``
            for NIfTI compatibility. Defaults to ``'LPS+'``, which is the
            system used by DICOM and ITK.
        weights_dir (str, optional): Path to the model weights (not publicly available). 
            If this is not provided the function will attempt to download from 
            private miblab research storage, and throw an exception if 
            the caller does not have access rights.
        threshold (float, optional): Probability threshold for background. 
            Defaults to 0.5.

    Returns:
        np.ndarray, np.ndarray:
            3D array containing integer segmentation labels matching the
            shape of ``input_array``. 
            4D array with probabilities for each class

    Example:
        Segment a 3D MRI NumPy array with isotropic voxels:

        >>> import numpy as np
        >>> import miblab_dl as dl
        >>> array = np.zeros((128, 128, 64), dtype=np.float32)
        >>> labels = dl.gnc_kidney(array)
    """
    if weights_dir is None:
        # This raises informative exceptions so no need to raise
        weights_dir = storage.fetch("kellner_cortex_medulla_model", get_cache_dir())

    if affine is None:
        if spacing is None:
            affine = np.eye(4)
        else:
            if len(spacing) != 3:
                raise ValueError(
                    f"spacing must have 3 elements (x, y, z), got {len(spacing)}"
                )
            affine = np.diag([*spacing, 1.0])

    # Create volumes
    volumes_orig = [vreg.volume(input_array[...,i], affine) for i in [0,1]]

    # Reslice to axial
    volumes_axial = [v.reslice(orient='axial', spacing=(1.0, 1.0, 1.0)) for v in volumes_orig]

    # Convert from ref to RAS+ for nifti
    volumes_nifti = [v.convert(ref, "RAS+") for v in volumes_axial]
    affine_nifti = volumes_nifti[0].affine

    # Generate ninabel images for saving
    water_img = nib.Nifti1Image(volumes_nifti[0].values, affine_nifti)
    fat_img = nib.Nifti1Image(volumes_nifti[1].values, affine_nifti)    

    # Load the model weights
    modelfile = os.path.join(weights_dir, "model_patchwork.json")
    model_kid = patchwork.PatchWorkModel.load(modelfile)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        out_file = tmp_path / "probmap.nii.gz"
        water_file = tmp_path / "water.nii.gz"
        fat_file = tmp_path / "fat.nii.gz"

        nib.save(water_img, water_file)
        nib.save(fat_img, fat_file)

        model_kid.apply_on_nifti(
            [water_file, fat_file], 
            out_file,
            generate_type='random', 
            repetitions=8, 
            num_chunks=5,
            branch_factor=4, 
            lazyEval={'fraction':0.5,'selfref':1},
            level="mix",
            out_typ='uint8',
            augment= {},       
        )
        seg_img = nib.load(out_file)
        prob_image = np.asarray(seg_img.dataobj)

    # Build probability volumes
    prob_vol_axial = [vreg.volume(prob_image[...,i], affine_nifti) for i in range(prob_image.shape[-1])]

    # Convert from RAS+ to ref
    prob_vol_axial = [v.convert("RAS+", ref) for v in prob_vol_axial]

    # Reslice to original orientation
    prob_vol_orig = [v.slice_like(volumes_orig[0]) for v in prob_vol_axial]

    # Rebuild prob array
    prob_image_orig = np.stack([v.values for v in prob_vol_orig], axis=-1)

    # Probabilities to labels
    max_probs = np.max(prob_image_orig, axis=-1)
    labels = np.argmax(prob_image_orig, axis=-1) + 1
    labels[max_probs < threshold] = 0  

    return labels, prob_image_orig


