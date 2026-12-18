from io import BytesIO

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.main import MAX_UPLOAD, ScanCache, app
from app.volume import load_scan


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from pytest import MonkeyPatch

    with MonkeyPatch.context() as patch:
        patch.setenv("SAMPLE_PATH", str(tmp_path_factory.mktemp("sample") / "sample_phantom.nii.gz"))
        with TestClient(app) as http:
            yield http


def test_sample_end_to_end(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    scan = client.get("/api/sample").json()
    assert scan["modality"] == "CT"
    assert scan["initial_slices"] == [92, 67, 82]
    for axis, shape in [("axial", (144, 160)), ("sagittal", (160, 128)), ("coronal", (144, 128))]:
        response = client.get(f"/api/slice/{scan['scan_id']}/{axis}/64?level=40&width=400")
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        with Image.open(BytesIO(response.content)) as image:
            assert image.format == "PNG" and image.size == shape and image.mode == "L"
    response = client.get(f"/api/mesh/{scan['scan_id']}?threshold=300&format=binary")
    assert response.status_code == 200 and response.content.startswith(b"MVM1")
    assert len(response.content) > 1000


def test_upload_and_retrieve(client, tmp_path):
    path = tmp_path / "anonymous.nii.gz"
    voxels = np.zeros((10, 10, 10), dtype=np.int16)
    voxels[2:8, 2:8, 2:8] = 200
    nib.save(nib.Nifti1Image(voxels, np.eye(4)), path)
    response = client.post("/api/upload", files={"files": (path.name, path.read_bytes())})
    assert response.status_code == 201
    scan = response.json()
    assert scan["dimensions"] == [10, 10, 10]
    mesh = client.get(f"/api/mesh/{scan['scan_id']}?threshold=100").json()
    assert mesh["space"] == "RAS-mm" and mesh["vertices"] and mesh["faces"]
    assert client.get(f"/api/mesh/{scan['scan_id']}?threshold=999").json()["faces"] == []


@pytest.mark.parametrize(("route", "status"), [
    ("/api/slice/missing/axial/0", 404),
    ("/api/slice/sample-phantom/oblique/0", 422),
    ("/api/slice/sample-phantom/axial/-1", 422),
    ("/api/slice/sample-phantom/axial/128", 422),
    ("/api/slice/sample-phantom/axial/0?width=0", 422),
    ("/api/mesh/sample-phantom?threshold=nan", 422),
])
def test_invalid_slice_and_mesh_requests(client, route, status):
    assert client.get(route).status_code == status


def test_rejects_invalid_upload_and_oversize(client):
    assert client.post("/api/upload", files={"files": ("test.dcm", b"bad")}).status_code == 422
    assert client.post("/api/upload", headers={"content-length": str(MAX_UPLOAD + 1)}).status_code == 413


def test_cache_expiry_and_lru(tmp_path, monkeypatch):
    path = tmp_path / "cache.nii"
    nib.save(nib.Nifti1Image(np.zeros((3, 3, 3), dtype=np.int16), np.eye(4)), path)
    volume = load_scan([path])
    time = 100
    monkeypatch.setattr("app.main.monotonic", lambda: time)
    monkeypatch.setattr("app.main.CACHE_BYTES", volume.data.nbytes * 2)
    cache = ScanCache()
    a, b = cache.add(volume), cache.add(volume)
    assert cache.get(a) is volume
    c = cache.add(volume)
    assert b not in cache.items and set(cache.items) == {a, c}
    time += 1801
    cache.expire(time)
    assert not cache.items and cache.bytes == 0
