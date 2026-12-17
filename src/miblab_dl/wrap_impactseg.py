import sys
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Sequence

import SimpleITK as sitk
import nibabel as nib
import numpy as np
import vreg


def impactseg(
    input_array: np.ndarray,
    spacing: Optional[Sequence[float]] = None,
    affine: Optional[np.ndarray] = None,
    ref: str = "LPS+",
    task: str = "fine-3d",
    gpu: Optional[int] = None,
    ensemble: int = 0,
    verbose=False,
) -> np.ndarray:
    """Thin wrapper for IMPACT-Seg operating on NumPy arrays.

    Source: `IMPACT-Seg <https://github.com/HEMONCedric/IMPACTSeg>`_. A single
    model segments CT, CBCT and MRI into one consistent label set. Requires
    the ``impact-seg-konfai`` package (``pip install impact-seg-konfai``);
    model weights are downloaded on first use.

    Args:
        input_array (np.ndarray): 3D image volume to be segmented.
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
        task (str, optional): IMPACT-Seg model to run: ``'fine-3d'`` (126
            structures, most accurate), ``'fine-2.5d'`` (126 structures,
            lighter) or ``'coarse-3d'`` (11 body-region and tissue classes).
            Defaults to ``'fine-3d'``.
        gpu (int, optional): GPU id to run on. Defaults to ``None`` (CPU).
        ensemble (int, optional): Number of folds to ensemble. ``1`` is about
            five times faster than the full five-fold ensemble. Defaults to
            ``0`` (the default of the model bundle).
        verbose (bool, optional): If True, print logging messages.
            Defaults to False.

    Returns:
        np.ndarray:
            3D array containing integer segmentation labels matching the shape of
            ``input_array``. See `labels.json
            <https://github.com/HEMONCedric/IMPACTSeg/blob/main/configs/labels.json>`_
            for the mapping from label values to anatomical structures.

    Example:
        Segment a 3D NumPy array with isotropic voxels:

        >>> import numpy as np
        >>> import miblab_dl as dl
        >>> array = np.zeros((128, 128, 64), dtype=np.float32)
        >>> labels = dl.impactseg(array, task='coarse')
    """
    # Locate the CLI (also works when the environment is not activated)
    exe = shutil.which("impact-seg-konfai")
    if exe is None:
        scripts = Path(sys.executable).parent
        for folder in (scripts, scripts / "Scripts", scripts / "bin"):
            for name in ("impact-seg-konfai", "impact-seg-konfai.exe"):
                if (folder / name).exists():
                    exe = str(folder / name)
                    break
            if exe:
                break
    if exe is None:
        raise RuntimeError(
            "impact-seg-konfai was not found. Install it with "
            "'pip install impact-seg-konfai'."
        )

    if affine is None:
        if spacing is None:
            affine = np.eye(4)
        else:
            if len(spacing) != 3:
                raise ValueError(f"spacing must have 3 elements (x, y, z), got {len(spacing)}")
            affine = np.diag([*spacing, 1.0])

    vol = vreg.volume(input_array, affine).convert(ref, "RAS+")
    affine = vol.affine

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        in_file = tmp / "image.nii.gz"
        out_dir = tmp / "output"

        nib.save(nib.Nifti1Image(input_array, affine), in_file)

        cmd = [exe, "segment", task, "-i", str(in_file), "-o", str(out_dir)]
        if gpu is not None:
            cmd += ["--gpu", str(gpu)]
        if ensemble:
            cmd += ["--ensemble", str(ensemble)]
        if not verbose:
            cmd.append("--quiet")

        # Run inside the temp folder, so that anything written to a default
        # relative location (e.g. ./Output) is found and cleaned up too.
        lines = []
        with subprocess.Popen(
            cmd,
            cwd=tmp,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as proc:
            for line in proc.stdout:
                lines.append(line)
                if verbose:
                    print(line, end="")

        if proc.returncode != 0:
            raise RuntimeError(
                f"impact-seg-konfai failed with exit code {proc.returncode}.\n"
                + "".join(lines[-30:])
            )

        # The app writes the label map on the grid of the input image, in a
        # per-case subfolder (e.g. output/ImpactSeg-coarse-3d/Output/P000/Output.mha)
        files = [p for p in tmp.rglob("*") if p.is_file() and p != in_file]
        if verbose:
            print("Output files:", [str(p.relative_to(tmp)) for p in files])

        image_files = [
            p for p in files
            if p.name.endswith((".mha", ".mhd", ".nii", ".nii.gz"))
        ]
        if len(image_files) != 1:
            raise RuntimeError(
                "Expected exactly one image file in the output, found: "
                f"{[str(p.relative_to(tmp)) for p in files]}"
            )

        # SimpleITK returns arrays as (z, y, x); transpose to (x, y, z) to
        # match the axis order of the input array.
        img = sitk.ReadImage(str(image_files[0]))
        label_image = np.transpose(sitk.GetArrayFromImage(img), (2, 1, 0))
        label_image = label_image.astype(np.int16)

    if label_image.shape != input_array.shape:
        raise RuntimeError(
            f"Output shape {label_image.shape} does not match input shape "
            f"{input_array.shape}."
        )
    return label_image