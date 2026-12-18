---
title: Real-Time 3D Medical Volume Viewer
emoji: 🩻
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: CT/MR viewer with axial, sagittal, coronal and 3D views
---

# Real-Time 3D Medical Volume Viewer

Explore CT and MR scans in axial, sagittal, coronal, and interactive 3D views. The application runs locally. Its deterministic synthetic CT phantom includes a modeled skull and jaw, teeth, cervical vertebrae, orbital and sinus cavities, brain ventricles, and a high-contrast lesion.

## Architecture

```text
 Browser  [Next.js App Router + React + Tailwind + Three.js]
    |
    |  same-origin HTTP: multipart upload, PNG slices, binary mesh
    v
 Next.js route handler  [streams requests and responses]
    |
    v
 FastAPI  [header validation and geometry normalization]
    |
    +-- nibabel / pydicom --> float32 RAS volume --> bounded memory cache
    +-- NumPy / Pillow   --> windowed axial, sagittal, coronal PNGs
    +-- SciPy / skimage  --> preview isosurface in RAS millimeters
```

## Sample scans

- **Brain MRI (default):** the MNI ICBM152 2009 nonlinear symmetric T1 template, an average of real MRI scans. The Docker build copies it out of the `nilearn` wheel with `backend/scripts/fetch_sample_mri.py`; `nilearn` itself is not installed. Template © 1993–2009 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University.
- **CT phantom:** the deterministic synthetic head phantom described above.

The viewer opens the MRI sample automatically. Default 3D surfaces for both samples are computed in the background at startup and cached, so the 3D view appears quickly even on small hosts.

## Docker quickstart

With the Docker engine and Compose v2 running, start the stack from the repository root.

```sh
docker compose up --build
```

Open [http://localhost:3001](http://localhost:3001) and click **Load Sample CT Phantom**. The backend image generates the phantom during the image build. A local backend also generates it automatically if the file is absent.

Upload one `.nii` or `.nii.gz` file, or select all `.dcm` files for one series together. Move the per-plane slice controls and adjust the shared contrast controls. In 3D, drag to orbit, scroll to zoom, and use **Fit view** to recenter. The sample opens on the lesion in all three planes, including axial slice 83. Lower surface opacity to inspect interior structures.

Stop the stack with `docker compose down`.

## Render (free)

`render.yaml` deploys the root `Dockerfile` as one free web service. In Render, choose **New > Blueprint** and select this repository. The blueprint lowers the scan cache to 96 MB, uploads to 60 MB, and runs one upload at a time so the service stays within 512 MB of RAM. Free services sleep after 15 idle minutes, so the first request after a pause takes about a minute.

## Hugging Face Spaces

The root `Dockerfile` builds one container for [Hugging Face Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker). It runs FastAPI on `127.0.0.1:8000` and serves the Next.js app on port `7860`, which the Space exposes. The YAML block at the top of this README configures the Space. The public demo shows a notice asking visitors to upload only de-identified scans.

## Local development

Run the commands in two terminals. Use Python 3.11, Node.js 24, and pnpm 10.30.3.

```sh
cd backend
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m uvicorn app.main:app --reload --no-access-log
```

On Windows PowerShell, activate the environment with `& .\.venv\Scripts\Activate.ps1` in place of the `source` command.

```sh
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

Run `pnpm typecheck` and `pnpm build` in `frontend/` to verify TypeScript and the production bundle. Set `API_ORIGIN` for the Next.js server when FastAPI listens somewhere other than `http://127.0.0.1:8000`. Set `SAMPLE_PATH` for FastAPI to change the local phantom path. Use the generator in `backend/` to create it explicitly.

```sh
python scripts/generate_sample_scan.py --output data/sample_phantom.nii.gz
```

## API

| Method and path | Input and response |
| --- | --- |
| `GET /api/health` | Readiness after the phantom has loaded |
| `GET /api/sample?name=mri\|phantom` | Sample identifier, dimensions, spacing, modality, units, intensity range, and display defaults. `mri` returns 404 when the MRI sample was not bundled. |
| `POST /api/upload` | Multipart field `files`, repeated for DICOM stacks. Returns scan metadata with HTTP 201. |
| `GET /api/slice/{scan_id}/{axis}/{index}` | Returns a grayscale PNG at the zero-based index for `axial`, `sagittal`, or `coronal`. The `level` and `width` query parameters are optional. |
| `GET /api/mesh/{scan_id}` | Optional `threshold` and `format=json\|binary`. JSON contains indexed triangles and vertices in RAS millimeters. |

The binary format starts with ASCII `MVM1`, then little-endian uint32 vertex and triangle counts. Packed little-endian float32 XYZ vertices and uint32 triangle indices follow. Empty surfaces return zero counts. Use the metadata defaults for scans whose intensity units differ from HU.

```sh
curl -F "files=@scan.nii.gz" http://localhost:3001/api/upload
curl -o axial.png 'http://localhost:3001/api/slice/sample-phantom/axial/82?level=40&width=400'
curl -o surface.json 'http://localhost:3001/api/mesh/sample-phantom?threshold=300'
```

## Geometry and operational limits

- The viewer accepts scalar 3D NIfTI-1/2 files and geometrically consistent MONOCHROME2 CT/MR DICOM series. It supports classic slice stacks and spatial enhanced multiframe data. Compressed DICOM support depends on the installed pydicom decoders. Duplicate positions, temporal stacks with repeated positions, inconsistent geometry, and unsupported encodings return an error.
- DICOM slices are sorted by patient position projected onto the slice normal. Per-frame rescale is applied before rendering. NIfTI intensities retain their header scaling. NIfTI uploads report unknown modality because the format provides no standard CT/MR modality field. Unknown NIfTI spatial units are treated as millimeters.
- Volumes are normalized to RAS axes. Oblique stacks are linearly resampled for anatomical planes, while PNGs are displayed with the physical aspect ratio. Marching cubes uses a preview grid with a longest axis of up to 96 samples, so small features may be omitted from the surface.
- Upload requests require `Content-Length` and are limited to 160 MiB including multipart overhead. Each scan is limited to 1,024 files, 32 Mi voxels, and 1,024 voxels per axis. The process-local cache is capped at 512 MiB and 64 uploads, with a 30-minute idle expiry and least-recently-used eviction. Keep one API worker per instance. Restarting clears uploaded scans. Upload spools and temporary decoding files are removed when processing ends.
- Compose publishes only the viewer, on the loopback interface. The application has no authentication and is designed for local research, education, and engineering evaluation with de-identified scans. Clinical diagnosis requires independent validation. Shared deployments require authenticated access, TLS, and a data handling policy appropriate to the deployment.

## Demo GIF

The phantom workflow recording is reserved for `docs/demo.gif`.
