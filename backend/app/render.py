from io import BytesIO
import struct

import nibabel as nib
import numpy as np
from PIL import Image
from scipy.ndimage import zoom
from skimage.measure import marching_cubes

from .volume import ScanError, Volume

AXES = {"sagittal": 0, "coronal": 1, "axial": 2}


def extract_slice(data, axis, index):
    dimension = AXES[axis]
    if not 0 <= index < data.shape[dimension]:
        raise ScanError("Slice index is outside the scan.")
    return np.take(data, index, axis=dimension).T[::-1]


def window_pixels(data, level, width, *, hu=True):
    if not np.isfinite([level, width]).all() or width <= 0 or (hu and width < 1):
        raise ScanError("Window width must be positive and at least 1 for HU data.")
    if not hu:
        return np.rint(np.clip((data.astype(np.float64) - level) / width + 0.5, 0, 1) * 255).astype(np.uint8)
    pivot = level - 0.5
    if width == 1:
        return np.where(data > pivot, 255, 0).astype(np.uint8)
    return np.rint(np.clip((data.astype(np.float64) - pivot) / (width - 1) + 0.5, 0, 1) * 255).astype(np.uint8)


def slice_png(volume: Volume, axis, index, level, width):
    pixels = window_pixels(extract_slice(volume.data, axis, index), level, width, hu=volume.units == "HU")
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, "PNG", compress_level=1)
    return buffer.getvalue()


def surface_mesh(volume: Volume, threshold):
    data = volume.data
    empty = np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint32)
    if not volume.has_3d_extent or not float(data.min()) < threshold < float(data.max()):
        return empty
    shape = np.array(data.shape)
    target = np.maximum(2, np.rint(shape * min(1, 96 / shape.max())).astype(int))
    if np.any(target != shape):
        data = zoom(data, target / shape, order=1, prefilter=False)
    if not float(data.min()) < threshold < float(data.max()):
        return empty
    try:
        vertices, faces, _, _ = marching_cubes(
            data if data.flags.writeable else data.copy(), threshold,
            allow_degenerate=False, gradient_direction="ascent"
        )
    except RuntimeError:
        return empty
    if len(faces) > 250_000:
        raise ScanError("Surface is too complex. Choose a threshold with less isolated detail.")
    vertices *= (shape - 1) / (np.array(data.shape) - 1)
    return nib.affines.apply_affine(volume.affine, vertices).astype("<f4"), faces.astype("<u4")


def mesh_binary(vertices, faces):
    return b"".join((struct.pack("<4sII", b"MVM1", len(vertices), len(faces)), vertices.tobytes(), faces.tobytes()))
