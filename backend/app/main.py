from collections import OrderedDict
from dataclasses import replace
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Lock
from time import monotonic
from typing import Literal
from uuid import uuid4
import asyncio
import os

import numpy as np

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from skimage.filters import threshold_otsu
from starlette.datastructures import UploadFile
from starlette.concurrency import run_in_threadpool

from scripts.generate_sample_scan import generate_sample, sample_focus

from .render import mesh_binary, slice_png, surface_mesh
from .volume import ScanError, Volume, load_scan

# Limits can be lowered on small hosts (e.g. a 512 MB free instance) via environment variables.
MAX_UPLOAD = int(os.getenv("MAX_UPLOAD_MB", "160")) * 1024**2
MAX_FILES = 1024
CACHE_BYTES = int(os.getenv("CACHE_MB", "512")) * 1024**2
CACHE_TTL = 30 * 60
Axis = Literal["axial", "sagittal", "coronal"]


class ScanCache:
    def __init__(self):
        self.items: OrderedDict[str, tuple[float, Volume]] = OrderedDict()
        self.bytes = 0
        self.lock = Lock()

    def remove_oldest(self):
        _, (_, volume) = self.items.popitem(last=False)
        self.bytes -= volume.data.nbytes

    def expire(self, now):
        while self.items and next(iter(self.items.values()))[0] <= now:
            self.remove_oldest()

    def add(self, volume):
        scan_id = uuid4().hex
        with self.lock:
            now = monotonic()
            self.expire(now)
            while self.items and (self.bytes + volume.data.nbytes > CACHE_BYTES or len(self.items) >= 64):
                self.remove_oldest()
            self.items[scan_id] = (now + CACHE_TTL, volume)
            self.bytes += volume.data.nbytes
        return scan_id

    def get(self, scan_id):
        with self.lock:
            now = monotonic()
            self.expire(now)
            item = self.items.pop(scan_id, None)
            if item:
                self.items[scan_id] = (now + CACHE_TTL, item[1])
                return item[1]
        raise HTTPException(404, "Scan expired or was not found. Load it again.")


class MeshCache:
    """Small LRU of encoded sample meshes keyed by (scan id, threshold)."""

    def __init__(self, limit=16):
        self.items: OrderedDict[tuple[str, float], bytes] = OrderedDict()
        self.limit = limit
        self.lock = Lock()

    def get(self, key):
        with self.lock:
            value = self.items.pop(key, None)
            if value is not None:
                self.items[key] = value
            return value

    def put(self, key, value):
        with self.lock:
            self.items[key] = value
            while len(self.items) > self.limit:
                self.items.popitem(last=False)


def sample_mesh(app, scan_id, volume, threshold):
    key = (scan_id, float(threshold))
    cached = app.state.mesh_cache.get(key)
    if cached is None:
        cached = mesh_binary(*surface_mesh(volume, threshold))
        app.state.mesh_cache.put(key, cached)
    return cached


@asynccontextmanager
async def lifespan(app):
    path = Path(os.getenv("SAMPLE_PATH", "data/sample_phantom.nii.gz"))
    if not path.is_file():
        generate_sample(path)
    app.state.sample = load_scan([path], sample=True)
    app.state.sample_metadata = app.state.sample.metadata("sample-phantom")
    focus = sample_focus(path)
    if focus and all(i < n for i, n in zip(focus, app.state.sample_metadata["dimensions"], strict=True)):
        app.state.sample_metadata["initial_slices"] = focus
    app.state.samples = {"sample-phantom": (app.state.sample, app.state.sample_metadata)}
    mri_path = Path(os.getenv("MRI_SAMPLE_PATH", "data/sample_mri.nii.gz"))
    if mri_path.is_file():
        try:
            mri = replace(load_scan([mri_path]), modality="MR", units="Intensity")
            metadata = mri.metadata("sample-mri")
            # Otsu separates head from background, so the default 3D view shows the outer brain surface.
            metadata["threshold"] = float(threshold_otsu(mri.data[::2, ::2, ::2]))
            app.state.samples["sample-mri"] = (mri, metadata)
        except (ScanError, ValueError) as exc:
            print(f"MRI sample unavailable: {exc}")
    app.state.cache = ScanCache()
    app.state.mesh_cache = MeshCache()
    app.state.mesh_slots = BoundedSemaphore(2)
    app.state.upload_slots = asyncio.Semaphore(int(os.getenv("UPLOAD_SLOTS", "2")))

    async def prune():
        while True:
            await asyncio.sleep(60)
            with app.state.cache.lock:
                app.state.cache.expire(monotonic())

    async def warm_meshes():
        # Pre-compute default sample surfaces so the first visitor on a slow host sees 3D immediately.
        for scan_id, (volume, metadata) in app.state.samples.items():
            try:
                await asyncio.to_thread(sample_mesh, app, scan_id, volume, metadata["threshold"])
            except ScanError as exc:
                print(f"Surface warm-up skipped for {scan_id}: {exc}")

    cleanup = asyncio.create_task(prune())
    warm = asyncio.create_task(warm_meshes())
    try:
        yield
    finally:
        cleanup.cancel()
        warm.cancel()
        await asyncio.gather(cleanup, warm, return_exceptions=True)


app = FastAPI(title="Medical Volume Viewer", lifespan=lifespan)


@app.middleware("http")
async def private_responses(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


def volume_for(request, scan_id):
    if scan_id in request.app.state.samples:
        return request.app.state.samples[scan_id][0]
    return request.app.state.cache.get(scan_id)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/sample")
def sample(request: Request, name: Literal["phantom", "mri"] = "phantom"):
    entry = request.app.state.samples.get(f"sample-{name}")
    if entry is None:
        raise HTTPException(404, "This sample scan is not available on this server.")
    return entry[1]


def decode_upload(files):
    with TemporaryDirectory(prefix="mvv-") as directory:
        paths = []
        for index, item in enumerate(files):
            name = (item.filename or "").lower()
            suffix = next((ext for ext in (".nii.gz", ".nii", ".dcm") if name.endswith(ext)), None)
            if suffix is None:
                raise ScanError("Supported file extensions are .nii, .nii.gz, and .dcm.")
            path = Path(directory) / f"{index}{suffix}"
            with path.open("wb") as target:
                while chunk := item.file.read(1024**2):
                    target.write(chunk)
            paths.append(path)
        return load_scan(paths)


@app.post("/api/upload", status_code=201)
async def upload(request: Request):
    size = request.headers.get("content-length", "")
    if not size.isascii() or not size.isdecimal():
        raise HTTPException(411, "A Content-Length header is required.")
    if len(size) > 10 or int(size) > MAX_UPLOAD:
        raise HTTPException(413, "The multipart upload exceeds 160 MiB.")
    if request.app.state.upload_slots.locked():
        raise HTTPException(503, "Upload workers are busy. Try again shortly.")
    async with request.app.state.upload_slots:
        async with request.form(max_files=MAX_FILES, max_fields=0) as form:
            files = [value for _, value in form.multi_items()]
            if not files or any(not isinstance(value, UploadFile) for value in files):
                raise HTTPException(422, "Provide scan files as multipart fields.")
            try:
                volume = await run_in_threadpool(decode_upload, files)
            except ScanError as exc:
                raise HTTPException(422, str(exc)) from exc
        scan_id = request.app.state.cache.add(volume)
        return await run_in_threadpool(volume.metadata, scan_id)


@app.get("/api/slice/{scan_id}/{axis}/{index}", response_class=Response)
def render_slice(
    request: Request, scan_id: str, axis: Axis, index: int,
    level: float = Query(40, ge=-1e12, le=1e12),
    width: float = Query(400, ge=1e-12, le=2e12),
):
    volume = volume_for(request, scan_id)
    try:
        return Response(slice_png(volume, axis, index, level, width), media_type="image/png")
    except ScanError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/mesh/{scan_id}")
def mesh(
    request: Request, scan_id: str,
    threshold: float = Query(300, ge=-1e12, le=1e12),
    format: Literal["json", "binary"] = "json",
):
    volume = volume_for(request, scan_id)
    if format == "binary" and scan_id in request.app.state.samples and np.isfinite(threshold):
        cached = request.app.state.mesh_cache.get((scan_id, float(threshold)))
        if cached is not None:
            return Response(cached, media_type="application/octet-stream")
    slots = request.app.state.mesh_slots
    if not slots.acquire(blocking=False):
        raise HTTPException(503, "Surface workers are busy. Try again shortly.")
    try:
        if format == "binary" and scan_id in request.app.state.samples:
            return Response(sample_mesh(request.app, scan_id, volume, threshold), media_type="application/octet-stream")
        vertices, faces = surface_mesh(volume, threshold)
        if format == "binary":
            return Response(mesh_binary(vertices, faces), media_type="application/octet-stream")
        return JSONResponse({"vertices": vertices.tolist(), "faces": faces.tolist(), "space": "RAS-mm"})
    except ScanError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        slots.release()
