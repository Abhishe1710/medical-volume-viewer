import struct

import nibabel as nib
import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, EnhancedCTImageStorage, ExplicitVRLittleEndian, generate_uid

from app.render import extract_slice, mesh_binary, surface_mesh, window_pixels
from app.volume import ScanError, load_scan
from scripts.generate_sample_scan import generate_sample


def write_nifti(path, data, affine=None, unit="mm"):
    image = nib.Nifti1Image(data, np.eye(4) if affine is None else affine)
    image.header.set_xyzt_units(unit)
    nib.save(image, path)
    return path


def write_dicom(path, series, position, pixels, *, slope=2, intercept=-1024):
    metadata = FileMetaDataset()
    metadata.TransferSyntaxUID = ExplicitVRLittleEndian
    metadata.MediaStorageSOPClassUID = CTImageStorage
    metadata.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=metadata, preamble=b"\0" * 128)
    ds.SOPClassUID = metadata.MediaStorageSOPClassUID
    ds.SOPInstanceUID = metadata.MediaStorageSOPInstanceUID
    ds.SeriesInstanceUID = series
    ds.Modality = "CT"
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.SamplesPerPixel = 1
    ds.Rows, ds.Columns = pixels.shape
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.ImagePositionPatient = [0, 0, position]
    ds.PixelSpacing = [0.7, 0.8]
    ds.SliceThickness = 2.5
    ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
    ds.RescaleType = "HU"
    ds.PixelData = pixels.astype("<i2").tobytes()
    ds.save_as(path, enforce_file_format=True)
    return path


@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
def test_nifti_canonical_and_scaled(tmp_path, suffix):
    data = np.arange(4 * 5 * 6, dtype=np.int16).reshape(4, 5, 6)
    path = write_nifti(tmp_path / ("scan" + suffix), data, np.diag([-2, 3, 4, 1]))
    image = nib.load(path)
    scaled = nib.Nifti1Image(data, image.affine, image.header)
    scaled.header.set_slope_inter(2, -100)
    nib.save(scaled, path)
    volume = load_scan([path])
    np.testing.assert_array_equal(volume.data, data[::-1] * 2 - 100)
    assert volume.data.dtype == np.float32
    assert not volume.data.flags.writeable
    metadata = volume.metadata("id")
    assert metadata["spacing_mm"] == [2, 3, 4]
    assert metadata["modality"] == "Unknown"
    assert metadata["intensity_range"] == [-100, 138]


def test_nifti2_spacing_units(tmp_path):
    path = tmp_path / "scan.nii.gz"
    image = nib.Nifti2Image(np.ones((3, 4, 5), dtype=np.int16), np.diag([100, 200, 300, 1]))
    image.header.set_xyzt_units("micron")
    nib.save(image, path)
    volume = load_scan([path])
    assert volume.metadata("id")["spacing_mm"] == pytest.approx([0.1, 0.2, 0.3])


def test_rejects_oversize_nifti_header(tmp_path):
    path = write_nifti(tmp_path / "header.nii", np.ones((3, 4, 5), dtype=np.int16))
    with path.open("r+b") as file:
        file.seek(108)
        file.write(struct.pack("<f", 8 * 1024**2))
    with pytest.raises(ScanError, match="voxel offset"):
        load_scan([path])


def test_oblique_nifti_is_resampled_to_ras(tmp_path):
    angle = np.pi / 7
    c, s = np.cos(angle), np.sin(angle)
    affine = np.array([[c, -s, 0, 3], [s, c, 0, 4], [0, 0, 2, 5], [0, 0, 0, 1]])
    data = np.zeros((9, 8, 6), dtype=np.int16)
    data[2:7, 2:6, 1:5] = 100
    volume = load_scan([write_nifti(tmp_path / "oblique.nii", data, affine)])
    np.testing.assert_allclose(volume.affine[:3, :3], np.diag([1, 1, 2]), atol=1e-6)
    assert volume.data.shape[0] > data.shape[0]
    assert np.max(volume.data) == 100


def test_phantom_reproducibility_and_intensities(tmp_path):
    first = load_scan([generate_sample(tmp_path / "scan.nii.gz")], sample=True)
    second = load_scan([generate_sample(tmp_path / "again.nii.gz")], sample=True)
    np.testing.assert_array_equal(first.data, second.data)
    assert first.data.shape == (144, 160, 128)
    assert first.units == "HU"
    assert first.data[92, 67, 82] > 400
    assert first.data[0, 0, 0] < -950
    assert np.max(first.data) > 1000
    assert first.metadata("sample")["spacing_mm"] == pytest.approx([1.2, 1.2, 1.5])


def test_dicom_uses_spatial_order_and_per_slice_rescale(tmp_path):
    uid = generate_uid()
    pixels = np.arange(12).reshape(3, 4)
    high = write_dicom(tmp_path / "a.dcm", uid, 2.5, pixels, slope=3)
    low = write_dicom(tmp_path / "z.dcm", uid, 0, pixels)
    volume = load_scan([high, low])
    assert volume.modality == "CT" and volume.units == "HU"
    assert volume.metadata("id")["spacing_mm"] == pytest.approx([0.8, 0.7, 2.5])
    np.testing.assert_array_equal(volume.data[:, :, 0], pixels.T[::-1, ::-1] * 2 - 1024)
    np.testing.assert_array_equal(volume.data[:, :, 1], pixels.T[::-1, ::-1] * 3 - 1024)


def test_enhanced_dicom_uses_frame_geometry(tmp_path):
    pixels = np.arange(12).reshape(3, 4)
    path = write_dicom(tmp_path / "enhanced.dcm", generate_uid(), 0, pixels)
    ds = pydicom.dcmread(path)
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = EnhancedCTImageStorage
    ds.NumberOfFrames = 2
    shared, measures, orientation = Dataset(), Dataset(), Dataset()
    measures.PixelSpacing = ds.PixelSpacing
    orientation.ImageOrientationPatient = ds.ImageOrientationPatient
    shared.PixelMeasuresSequence = [measures]
    shared.PlaneOrientationSequence = [orientation]
    ds.SharedFunctionalGroupsSequence = [shared]
    ds.PerFrameFunctionalGroupsSequence = []
    for z, slope in [(3, 3), (0, 2)]:
        frame, position, rescale = Dataset(), Dataset(), Dataset()
        position.ImagePositionPatient = [0, 0, z]
        rescale.RescaleSlope, rescale.RescaleIntercept, rescale.RescaleType = slope, -100, "HU"
        frame.PlanePositionSequence = [position]
        frame.PixelValueTransformationSequence = [rescale]
        ds.PerFrameFunctionalGroupsSequence.append(frame)
    ds.PixelData = np.stack([pixels, pixels + 1]).astype("<i2").tobytes()
    ds.save_as(path, enforce_file_format=True)
    volume = load_scan([path])
    assert volume.metadata("id")["spacing_mm"][-1] == pytest.approx(3)
    np.testing.assert_array_equal(volume.data[:, :, 0], (pixels + 1).T[::-1, ::-1] * 2 - 100)
    np.testing.assert_array_equal(volume.data[:, :, 1], pixels.T[::-1, ::-1] * 3 - 100)


def test_single_dicom_remains_one_slice(tmp_path):
    path = write_dicom(tmp_path / "single.dcm", generate_uid(), 9, np.ones((3, 4)))
    volume = load_scan([path])
    assert volume.data.shape == (4, 3, 1)
    assert all(array.shape == (0, 3) for array in surface_mesh(volume, -1023))


@pytest.mark.parametrize("positions", [(0, 0, 2), (0, 2, 5)])
def test_dicom_rejects_bad_stacks(tmp_path, positions):
    uid = generate_uid()
    paths = [write_dicom(tmp_path / f"{i}.dcm", uid, z, np.zeros((3, 4))) for i, z in enumerate(positions)]
    with pytest.raises(ScanError, match="duplicate|uniformly spaced"):
        load_scan(paths)


def test_dicom_rejects_mixed_series(tmp_path):
    paths = [write_dicom(tmp_path / f"{i}.dcm", generate_uid(), i, np.zeros((3, 4))) for i in range(2)]
    with pytest.raises(ScanError, match="consistent"):
        load_scan(paths)


@pytest.mark.parametrize("suffix", [".nii", ".nii.gz", ".dcm", ".zip"])
def test_rejects_invalid_file(tmp_path, suffix):
    path = tmp_path / ("broken" + suffix)
    path.write_bytes(b"invalid data")
    with pytest.raises(ScanError):
        load_scan([path])


@pytest.mark.parametrize("shape", [(3, 4), (3, 4, 5, 2), (1025, 2, 2)])
def test_rejects_unsupported_dimensions(tmp_path, shape):
    path = write_nifti(tmp_path / "unsupported.nii", np.zeros(shape, dtype=np.int16))
    with pytest.raises(ScanError, match="scalar 3D"):
        load_scan([path])


def test_rejects_nonfinite_voxels(tmp_path):
    path = write_nifti(tmp_path / "nan.nii", np.full((3, 3, 3), np.nan, dtype=np.float32))
    with pytest.raises(ScanError, match="non-finite"):
        load_scan([path])


@pytest.mark.parametrize(("axis", "reference"), [
    ("axial", lambda data: data[:, :, 1]),
    ("sagittal", lambda data: data[1, :, :]),
    ("coronal", lambda data: data[:, 1, :]),
])
def test_slice_planes_and_bounds(axis, reference):
    data = np.arange(60).reshape(3, 4, 5)
    np.testing.assert_array_equal(extract_slice(data, axis, 1), reference(data).T[::-1])
    for index in (-1, 5):
        with pytest.raises(ScanError):
            extract_slice(data, axis, index)


def test_dicom_linear_window_edges_and_clipping():
    data = np.array([-250, -160, 39.5, 239, 400])
    np.testing.assert_array_equal(window_pixels(data, 40, 400), [0, 0, 128, 255, 255])
    np.testing.assert_array_equal(window_pixels(np.array([0.49, 0.5, 0.51]), 1, 1), [0, 0, 255])
    for width in (0, np.inf, np.nan):
        with pytest.raises(ScanError):
            window_pixels(data, 0, width)


def test_continuous_window_handles_fractional_mr_intensities():
    data = np.array([0, 0.25, 0.5, 0.75, 1])
    np.testing.assert_array_equal(window_pixels(data, 0.5, 0.5, hu=False), [0, 0, 128, 255, 255])


def test_mesh_coordinates_faces_and_binary_frame(tmp_path):
    data = np.zeros((10, 10, 10), dtype=np.int16)
    data[2:7, 2:7, 2:7] = 100
    volume = load_scan([write_nifti(tmp_path / "cube.nii", data, np.diag([2, 3, 4, 1]))])
    vertices, faces = surface_mesh(volume, 50)
    np.testing.assert_allclose(vertices.min(axis=0), [3, 4.5, 6])
    np.testing.assert_allclose(vertices.max(axis=0), [13, 19.5, 26])
    assert faces.min() >= 0 and faces.max() < len(vertices)
    binary = mesh_binary(vertices, faces)
    assert struct.unpack("<4sII", binary[:12]) == (b"MVM1", len(vertices), len(faces))
    assert len(binary) == 12 + vertices.nbytes + faces.nbytes
