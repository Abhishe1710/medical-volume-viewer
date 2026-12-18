from dataclasses import dataclass
from gzip import open as gzip_open
from itertools import product
from pathlib import Path
from zlib import error as CompressionError

import nibabel as nib
import numpy as np
import pydicom
from pydicom.pixels import iter_pixels
from scipy.ndimage import affine_transform

MAX_AXIS = 1024
MAX_VOXELS = 32 * 1024**2


class ScanError(ValueError):
    pass


def check_shape(shape):
    if len(shape) != 3 or any(n < 1 or n > MAX_AXIS for n in shape):
        raise ScanError("Expected a scalar 3D scan with 1–1024 voxels per axis.")
    if np.prod(shape, dtype=np.int64) > MAX_VOXELS:
        raise ScanError("Scan exceeds the 32 Mi-voxel limit.")
    if sum(n > 1 for n in shape) < 2:
        raise ScanError("Expected at least one 2D image.")


@dataclass(frozen=True)
class Volume:
    data: np.ndarray
    affine: np.ndarray
    modality: str
    units: str
    source: str
    has_3d_extent: bool

    def metadata(self, scan_id):
        minimum, maximum = float(self.data.min()), float(self.data.max())
        sample = self.data.ravel()[::max(1, self.data.size // 100_000)]
        low, high = map(float, np.percentile(sample, [1, 99]))
        level, width = (40.0, 400.0) if self.units == "HU" else (
            (low + high) / 2, max(1e-12, high - low) if maximum > minimum else 1.0
        )
        threshold = 300 if self.units == "HU" and minimum < 300 < maximum else (
            minimum + (maximum - minimum) * 0.65
        )
        return {
            "scan_id": scan_id, "dimensions": self.data.shape,
            "spacing_mm": nib.affines.voxel_sizes(self.affine).tolist(),
            "modality": self.modality, "units": self.units, "source": self.source,
            "has_3d_extent": self.has_3d_extent,
            "intensity_range": [minimum, maximum], "threshold": threshold,
            "window_level": level, "window_width": width,
        }


def normalize(data, affine, modality, units, source):
    if not np.isfinite(data).all() or float(np.max(np.abs(data))) > 1e12:
        raise ScanError("Voxel intensities are non-finite or outside the supported range.")
    if (not np.isfinite(affine).all() or np.linalg.matrix_rank(affine[:3, :3]) != 3
            or np.max(np.abs(affine[:3, 3])) > 1e6):
        raise ScanError("Scan geometry is invalid.")
    has_3d_extent = min(data.shape) >= 2
    image = nib.as_closest_canonical(nib.Nifti1Image(data, affine))
    data, affine = np.asarray(image.dataobj), image.affine
    spacing = nib.affines.voxel_sizes(affine)
    if np.any(spacing < 0.001) or np.any(spacing > 1000):
        raise ScanError("Voxel spacing is outside the supported range.")
    diagonal = np.diag(spacing)
    if not np.allclose(affine[:3, :3], diagonal, atol=1e-5, rtol=1e-5):
        corners = np.array(list(product(*[(0, n - 1) for n in data.shape])))
        world = nib.affines.apply_affine(affine, corners)
        lower, upper = world.min(axis=0), world.max(axis=0)
        grid_shape = np.ceil((upper - lower) / spacing) + 1
        if np.any(grid_shape > MAX_AXIS):
            raise ScanError("Resampled scan exceeds the supported dimensions.")
        shape = tuple(grid_shape.astype(int))
        check_shape(shape)
        target = np.eye(4)
        target[:3, :3], target[:3, 3] = diagonal, lower
        mapping = np.linalg.solve(affine, target)
        data = affine_transform(
            data, mapping[:3, :3], mapping[:3, 3], output_shape=shape,
            order=1, mode="grid-constant", cval=float(data.min()), prefilter=False,
        )
        affine = target
    data = np.ascontiguousarray(data, dtype=np.float32)
    data.setflags(write=False)
    affine.setflags(write=False)
    return Volume(data, affine, modality, units, source, has_3d_extent)


def load_nifti(path, sample):
    opener = gzip_open if path.name.lower().endswith(".gz") else open
    with opener(path, "rb") as stream:
        prefix = stream.read(4)
        sizes = {int.from_bytes(prefix, endian) for endian in ("little", "big")}
        if 348 in sizes:
            header_class = nib.Nifti1Header
        elif 540 in sizes:
            header_class = nib.Nifti2Header
        else:
            raise ScanError("Expected a NIfTI-1 or NIfTI-2 header.")
        stream.seek(0)
        header = header_class(stream.read(header_class.sizeof_hdr), check=False)
        check_shape(header.get_data_shape())
        if not header.is_single or bytes(header["magic"]).rstrip(b"\0\r\n\x1a") not in {b"n+1", b"n+2"}:
            raise ScanError("Expected a single-file NIfTI image.")
        if not header_class.sizeof_hdr + 4 <= header.get_data_offset() <= 4 * 1024**2:
            raise ScanError("NIfTI voxel offset is invalid or the header exceeds 4 MiB.")
    image = nib.load(path, mmap=False)
    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
        raise ScanError("Expected a single-file NIfTI image.")
    check_shape(image.shape)
    if image.get_data_dtype().kind not in "iuf":
        raise ScanError("Only real scalar NIfTI voxels are supported.")
    unit, _ = image.header.get_xyzt_units()
    factor = {"meter": 1000, "mm": 1, "micron": 0.001, "unknown": 1}[unit]
    affine = image.affine.copy()
    affine[:3] *= factor
    return normalize(image.get_fdata(dtype=np.float32, caching="unchanged"), affine,
                     "CT" if sample else "Unknown", "HU" if sample else "Intensity", "NIfTI")


def dicom_value(ds, index, group, attribute):
    per_frame = getattr(ds, "PerFrameFunctionalGroupsSequence", [])
    shared = getattr(ds, "SharedFunctionalGroupsSequence", [])
    for entry in ([per_frame[index]] if per_frame else []) + list(shared):
        sequence = getattr(entry, group, [])
        if sequence and hasattr(sequence[0], attribute):
            return getattr(sequence[0], attribute)
    return getattr(ds, attribute, None)


def vector(value, size, label):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ScanError(f"Missing or invalid DICOM {label}.")
    return result


def load_dicom(paths):
    datasets = [pydicom.dcmread(path, stop_before_pixels=True) for path in paths]
    ref = datasets[0]
    rows, columns = int(ref.Rows), int(ref.Columns)
    modality = str(ref.Modality)
    if modality not in {"CT", "MR"}:
        raise ScanError("Expected CT or MR DICOM images.")
    counts = [int(getattr(ds, "NumberOfFrames", 1)) for ds in datasets]
    if any(count < 1 for count in counts):
        raise ScanError("Invalid DICOM frame count.")
    check_shape((columns, rows, sum(counts)))
    frames = []
    first_geometry = None
    for path, ds, count in zip(paths, datasets, counts, strict=True):
        for field in ("SeriesInstanceUID", "FrameOfReferenceUID", "Rows", "Columns", "Modality"):
            if getattr(ds, field, None) != getattr(ref, field, None):
                raise ScanError("Upload one consistent DICOM series at a time.")
        if not getattr(ds, "SeriesInstanceUID", None):
            raise ScanError("Missing DICOM Series Instance UID.")
        if int(ds.SamplesPerPixel) != 1 or ds.PhotometricInterpretation != "MONOCHROME2":
            raise ScanError("Expected scalar MONOCHROME2 pixel data.")
        if int(ds.BitsAllocated) not in {8, 16, 32} or getattr(ds, "ModalityLUTSequence", None):
            raise ScanError("Unsupported DICOM pixel encoding or modality LUT.")
        if count > 1 and len(getattr(ds, "PerFrameFunctionalGroupsSequence", [])) != count:
            raise ScanError("Multiframe DICOM requires geometry for each frame.")
        for index in range(count):
            def value(group, attribute):
                return dicom_value(ds, index, group, attribute)

            orientation = vector(value("PlaneOrientationSequence", "ImageOrientationPatient"), 6, "orientation")
            spacing = vector(value("PixelMeasuresSequence", "PixelSpacing"), 2, "pixel spacing")
            position = vector(value("PlanePositionSequence", "ImagePositionPatient"), 3, "position")
            x, y = orientation.reshape(2, 3)
            if np.any(spacing <= 0) or not np.allclose(
                [np.linalg.norm(x), np.linalg.norm(y), x @ y], [1, 1, 0], atol=1e-4
            ):
                raise ScanError("Invalid DICOM orientation or spacing.")
            geometry = np.r_[orientation, spacing]
            if first_geometry is None:
                first_geometry, normal = geometry, np.cross(x, y)
            if not np.allclose(geometry, first_geometry, atol=1e-4):
                raise ScanError("DICOM orientation or in-plane spacing varies.")
            slope = value("PixelValueTransformationSequence", "RescaleSlope")
            intercept = value("PixelValueTransformationSequence", "RescaleIntercept")
            unit = value("PixelValueTransformationSequence", "RescaleType")
            hu = (modality == "CT" and slope is not None and intercept is not None
                  and str(unit or "HU").upper() == "HU"
                  and "LOCALIZER" not in getattr(ds, "ImageType", [])
                  and getattr(ds, "MultiEnergyCTAcquisition", "NO") != "YES")
            slope, intercept = float(1 if slope is None else slope), float(0 if intercept is None else intercept)
            if slope == 0 or not np.isfinite([slope, intercept]).all():
                raise ScanError("Invalid DICOM rescale values.")
            frames.append((float(normal @ position), position, path, index, slope, intercept, hu))
    frames.sort(key=lambda frame: frame[0])
    if len(frames) > 1:
        if np.any(np.diff([frame[0] for frame in frames]) <= 1e-4):
            raise ScanError("DICOM contains duplicate slice positions.")
        offsets = np.diff([frame[1] for frame in frames], axis=0)
        step = np.median(offsets, axis=0)
        if not np.allclose(offsets, step, rtol=0.02, atol=0.02):
            raise ScanError("DICOM slices must form a uniformly spaced stack.")
    else:
        group = "PixelMeasuresSequence"
        thickness = dicom_value(ref, 0, group, "SpacingBetweenSlices")
        if thickness is None:
            thickness = dicom_value(ref, 0, group, "SliceThickness")
        if thickness is None or not np.isfinite(float(thickness)) or float(thickness) <= 0:
            raise ScanError("Single-slice DICOM requires positive through-plane spacing.")
        step = normal * float(thickness)
    data = np.empty((columns, rows, len(frames)), dtype=np.float32)
    slots = {path: {} for path in paths}
    for output, (_, _, path, index, slope, intercept, _) in enumerate(frames):
        slots[path][index] = (output, slope, intercept)
    for path, indices in slots.items():
        with path.open("rb") as stream:
            for index, pixels in enumerate(iter_pixels(stream, raw=True)):
                if index not in indices or pixels.shape != (rows, columns):
                    raise ScanError("DICOM pixel dimensions disagree with the header.")
                output, slope, intercept = indices.pop(index)
                data[:, :, output] = pixels.T.astype(np.float32) * slope + intercept
        if indices:
            raise ScanError("DICOM pixel data is incomplete.")
    x, y = first_geometry[:6].reshape(2, 3)
    affine = np.eye(4)
    affine[:3, 0] = x * first_geometry[7]
    affine[:3, 1] = y * first_geometry[6]
    affine[:3, 2], affine[:3, 3] = step, frames[0][1]
    return normalize(data, np.diag([-1, -1, 1, 1]) @ affine, modality,
                     "HU" if all(frame[-1] for frame in frames) else "Intensity", "DICOM")


def load_scan(paths: list[Path], *, sample=False):
    names = [path.name.lower() for path in paths]
    try:
        if len(paths) == 1 and names[0].endswith((".nii", ".nii.gz")):
            return load_nifti(paths[0], sample)
        if paths and all(name.endswith(".dcm") for name in names):
            return load_dicom(paths)
        raise ScanError("Select one .nii or .nii.gz file, or one series of .dcm files.")
    except ScanError:
        raise
    except (OSError, EOFError, ValueError, TypeError, AttributeError, KeyError, RuntimeError,
            OverflowError, IndexError, CompressionError, np.linalg.LinAlgError, nib.filebasedimages.ImageFileError,
            pydicom.errors.InvalidDicomError) as exc:
        raise ScanError("Scan could not be decoded. Check its header, geometry, and transfer syntax.") from exc
