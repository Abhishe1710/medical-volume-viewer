"use client";

import { type ChangeEvent, type CSSProperties, useEffect, useRef, useState } from "react";
import { api, errorMessage, type Scan } from "./lib";
import { Surface } from "./surface";

const planes = [
  { axis: "axial", title: "Axial", dimension: 2, horizontal: 0, vertical: 1, letters: ["L", "R", "A", "P"] },
  { axis: "sagittal", title: "Sagittal", dimension: 0, horizontal: 1, vertical: 2, letters: ["P", "A", "S", "I"] },
  { axis: "coronal", title: "Coronal", dimension: 1, horizontal: 0, vertical: 2, letters: ["L", "R", "S", "I"] },
] as const;

function Slider({ label, value, min, max, step = 1, display, onChange }: {
  label: string; value: number; min: number; max: number; step?: number;
  display?: string; onChange: (value: number) => void;
}) {
  return <label className="slider">
    <span>{label}</span><span className="slider-value" aria-hidden="true">{display ?? value.toLocaleString(undefined, { maximumFractionDigits: 2 })}</span>
    <input type="range" min={min} max={max} step={step} value={value} disabled={min === max}
      onChange={(event) => onChange(event.currentTarget.valueAsNumber)} />
  </label>;
}

function Slice({ scan, plane, index, level, width }: {
  scan: Scan; plane: typeof planes[number]; index: number; level: number; width: number;
}) {
  const [image, setImage] = useState("");
  const [status, setStatus] = useState("Loading slice…");
  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        const params = new URLSearchParams({ level: String(level), width: String(width) });
        const response = await api(`/api/slice/${scan.scan_id}/${plane.axis}/${index}?${params}`,
          { signal: controller.signal });
        const blob = await response.blob();
        if (controller.signal.aborted) return;
        setImage(URL.createObjectURL(blob));
        setStatus("");
      } catch (error) {
        if (controller.signal.aborted) return;
        setImage("");
        setStatus(errorMessage(error));
      }
    }, 45);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [scan.scan_id, plane.axis, index, level, width]);
  useEffect(() => () => { if (image) URL.revokeObjectURL(image); }, [image]);

  const horizontal = scan.dimensions[plane.horizontal] * scan.spacing_mm[plane.horizontal];
  const vertical = scan.dimensions[plane.vertical] * scan.spacing_mm[plane.vertical];
  return <div className="slice-stage" style={{ "--physical-ratio": horizontal / vertical } as CSSProperties}>
    {image && <div className="slice-image">
      <img src={image} alt={`${plane.title} scan slice`} draggable={false} />
      {plane.letters.map((letter, i) => <span className={`direction direction-${i}`} key={letter}>{letter}</span>)}
    </div>}
    {status && <p role="status" className="stage-status">{status}</p>}
  </div>;
}

function Viewer({ scan }: { scan: Scan }) {
  const [indices, setIndices] = useState(() => scan.initial_slices ?? scan.dimensions.map((n) => Math.floor(n / 2)));
  const [level, setLevel] = useState(scan.window_level);
  const [width, setWidth] = useState(scan.window_width);
  const [threshold, setThreshold] = useState(scan.threshold);
  const [opacity, setOpacity] = useState(1);
  const [low, high] = scan.intensity_range;
  const isCt = scan.units === "HU";
  const step = isCt ? 1 : Math.max(1e-12, (high - low) / 500);
  const minimumWidth = isCt ? 1 : Math.min(step, scan.window_width);
  const singleSlice = !scan.has_3d_extent;
  const levelMin = Math.min(low, scan.window_level);
  const levelMax = Math.max(high, scan.window_level);

  return <>
    <section className="settings" aria-label="Scan metadata and contrast controls">
      <dl className="metadata">
        <div><dt>Modality</dt><dd>{scan.modality}</dd></div>
        <div><dt>Format</dt><dd>{scan.source}</dd></div>
        <div><dt>Dimensions</dt><dd>{scan.dimensions.join(" × ")}</dd></div>
        <div><dt>Spacing</dt><dd>{scan.spacing_mm.map((n) => n.toLocaleString(undefined, { maximumFractionDigits: 3 })).join(" × ")} mm</dd></div>
      </dl>
      <div className="contrast">
        <Slider label={isCt ? "Window level (HU)" : "Window level"} value={level} min={levelMin} max={levelMax} step={step} onChange={setLevel} />
        <Slider label={isCt ? "Window width (HU)" : "Window width"} value={width} min={minimumWidth}
          max={Math.max(isCt ? 2500 : minimumWidth, high - low, scan.window_width)} step={step} onChange={setWidth} />
        <button type="button" className="button reset" onClick={() => { setLevel(scan.window_level); setWidth(scan.window_width); }}>Reset contrast</button>
      </div>
    </section>
    <div className="viewer-grid">
      {planes.map((plane) => {
        const index = indices[plane.dimension];
        return <section className="pane" key={plane.axis} aria-label={plane.title}>
          <header><h2>{plane.title}</h2><span>{index + 1} / {scan.dimensions[plane.dimension]}</span></header>
          <Slice scan={scan} plane={plane} index={index} level={level} width={width} />
          <div className="pane-controls">
            <Slider label={`${plane.title} slice`} value={index} min={0} max={scan.dimensions[plane.dimension] - 1}
              display={String(index + 1)} onChange={(next) => setIndices((previous) =>
                previous.map((value, dimension) => dimension === plane.dimension ? next : value))} />
          </div>
        </section>;
      })}
      <section className="pane" aria-label="3D surface">
        <header><h2>3D Surface</h2><span>Isosurface</span></header>
        {singleSlice ? <div className="surface-stage"><p className="stage-status">A 3D surface requires at least two voxels along each axis.</p></div> :
          <Surface scanId={scan.scan_id} threshold={threshold} opacity={opacity} />}
        <div className="pane-controls surface-controls">
          <Slider label={isCt ? "Threshold (HU)" : "Threshold"} value={threshold} min={singleSlice ? threshold : low}
            max={singleSlice ? threshold : high} step={step} onChange={setThreshold} />
          <Slider label="Opacity" value={opacity} min={singleSlice ? 1 : 0.05} max={1} step={0.01}
            display={`${Math.round(opacity * 100)}%`} onChange={setOpacity} />
        </div>
      </section>
    </div>
  </>;
}

export default function Home() {
  const [scan, setScan] = useState<Scan | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const loading = useRef(false);

  async function openScan(files?: File[], sample: "phantom" | "mri" = "mri") {
    if (loading.current) return;
    loading.current = true;
    setBusy(true);
    setError("");
    try {
      let response: Response;
      if (files) {
        const form = new FormData();
        files.forEach((file) => form.append("files", file));
        response = await api("/api/upload", { method: "POST", body: form });
      } else {
        response = await api(`/api/sample?name=${sample}`).catch((failure) => {
          // Fall back to the CT phantom when the MRI sample was not bundled into this build.
          if (sample === "mri") return api("/api/sample?name=phantom");
          throw failure;
        });
      }
      setScan(await response.json());
    } catch (failure) {
      setError(errorMessage(failure));
    } finally {
      loading.current = false;
      setBusy(false);
    }
  }

  // Open the showcase scan immediately so first-time visitors see images without clicking.
  useEffect(() => { void openScan(); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  function onFiles(event: ChangeEvent<HTMLInputElement>) {
    const files = Array.from(event.currentTarget.files ?? []);
    event.currentTarget.value = "";
    if (files.length) void openScan(files);
  }

  return <main className="shell">
    <header className="topbar">
      <div className="brand"><span className="brand-mark" aria-hidden="true">✛</span><h1>Volume Viewer</h1></div>
      <div className="actions">
        <input type="file" ref={input} multiple accept=".nii,.nii.gz,.dcm" onChange={onFiles} hidden />
        <button className="button" type="button" disabled={busy} onClick={() => input.current?.click()}>Upload scan</button>
        <button className="button" type="button" disabled={busy} onClick={() => void openScan(undefined, "phantom")}>CT Phantom</button>
        <button className="button primary" type="button" disabled={busy} onClick={() => void openScan(undefined, "mri")}>Load Sample Brain MRI</button>
      </div>
    </header>
    {error && <p role="alert" className="feedback error">{error}</p>}
    {busy && <p role="status" className="feedback">Loading scan…</p>}
    {scan ? <Viewer key={scan.scan_id} scan={scan} /> :
      <div className="empty">
        <h2>Open a CT or MR scan</h2>
        <p>Load the sample brain MRI (MNI152 template), the synthetic CT phantom, or upload one NIfTI file / one DICOM series.</p>
      </div>}
    <p className="notice">
      Public demo for research and education only. Not for clinical use. Upload de-identified scans only;
      uploads are held in memory, never written to permanent storage, and discarded after 30 idle minutes.
    </p>
  </main>;
}
