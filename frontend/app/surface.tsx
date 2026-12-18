"use client";

import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { api, errorMessage } from "./lib";

export function Surface({ scanId, threshold, opacity }: {
  scanId: string; threshold: number; opacity: number;
}) {
  const host = useRef<HTMLDivElement>(null);
  const runtime = useRef<{
    mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;
    fit: () => void; draw: () => void;
  } | null>(null);
  const [ready, setReady] = useState(false);
  const [notice, setNotice] = useState("Initializing WebGL…");
  const [contextLost, setContextLost] = useState(false);

  useEffect(() => {
    const element = host.current!;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      setNotice("WebGL 2 is unavailable. The slice views are still usable.");
      return;
    }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    element.append(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(37, 1, 0.01, 1000);
    camera.up.set(0, 0, 1);
    camera.position.set(1.6, 3, 1.2);
    const controls = new OrbitControls(camera, renderer.domElement);
    const mesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshStandardMaterial({
      color: "#a5e9e0", roughness: 0.72, side: THREE.DoubleSide,
    }));
    scene.add(mesh, new THREE.HemisphereLight("#efffff", "#283d59", 2.1));
    const light = new THREE.DirectionalLight("#d5eeff", 2.5);
    light.position.set(2, 3, 5);
    scene.add(light);

    const draw = () => renderer.render(scene, camera);
    const fit = () => {
      const radius = mesh.geometry.boundingSphere?.radius || 1;
      const center = mesh.geometry.boundingSphere?.center ?? new THREE.Vector3();
      const halfAngle = THREE.MathUtils.degToRad(camera.fov / 2);
      const angle = Math.min(halfAngle, Math.atan(Math.tan(halfAngle) * camera.aspect));
      const direction = camera.position.clone().sub(controls.target).normalize();
      controls.target.copy(center);
      camera.position.copy(center).addScaledVector(direction, 1.14 * radius / Math.sin(angle));
      camera.near = radius / 200;
      camera.far = radius * 200 + camera.position.distanceTo(center);
      controls.minDistance = radius / 15;
      controls.maxDistance = radius * 50;
      camera.updateProjectionMatrix();
      controls.update();
      draw();
    };
    const resize = new ResizeObserver(() => {
      const { clientWidth: width, clientHeight: height } = element;
      if (!width || !height) return;
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height, false);
      draw();
    });
    const lost = (event: Event) => { event.preventDefault(); setContextLost(true); };
    const restored = () => { setContextLost(false); draw(); };
    renderer.domElement.addEventListener("webglcontextlost", lost);
    renderer.domElement.addEventListener("webglcontextrestored", restored);
    resize.observe(element);
    controls.addEventListener("change", draw);
    runtime.current = { mesh, fit, draw };
    setReady(true);
    return () => {
      runtime.current = null;
      resize.disconnect();
      controls.dispose();
      mesh.geometry.dispose();
      mesh.material.dispose();
      renderer.domElement.removeEventListener("webglcontextlost", lost);
      renderer.domElement.removeEventListener("webglcontextrestored", restored);
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    };
  }, []);

  useEffect(() => {
    const initialized = runtime.current;
    if (!initialized) return;
    initialized.mesh.material.opacity = opacity;
    initialized.mesh.material.transparent = opacity < 1;
    initialized.mesh.material.depthWrite = opacity === 1;
    initialized.mesh.material.needsUpdate = true;
    initialized.draw();
  }, [opacity, ready]);

  useEffect(() => {
    if (!ready) return;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      setNotice("Extracting surface…");
      try {
        const response = await api(`/api/mesh/${scanId}?threshold=${threshold}&format=binary`, { signal: controller.signal });
        const buffer = await response.arrayBuffer();
        if (controller.signal.aborted || !runtime.current) return;
        const view = new DataView(buffer);
        if (buffer.byteLength < 12 || view.getUint32(0) !== 0x4d564d31) throw new Error("Invalid surface response.");
        const vertices = view.getUint32(4, true);
        const faces = view.getUint32(8, true);
        if (buffer.byteLength !== 12 + 12 * (vertices + faces)) throw new Error("Incomplete surface response.");
        const { mesh, fit, draw } = runtime.current;
        const first = !mesh.geometry.boundingSphere;
        const geometry = new THREE.BufferGeometry();
        if (vertices && faces) {
          geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(buffer, 12, vertices * 3), 3));
          geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(buffer, 12 + vertices * 12, faces * 3), 1));
          geometry.computeVertexNormals();
          geometry.computeBoundingSphere();
        }
        mesh.geometry.dispose();
        mesh.geometry = geometry;
        if (first && geometry.boundingSphere) fit();
        else draw();
        setNotice(vertices && faces ? "" : "No 3D surface at this threshold.");
      } catch (error) {
        if (controller.signal.aborted) return;
        if (runtime.current) {
          runtime.current.mesh.geometry.dispose();
          runtime.current.mesh.geometry = new THREE.BufferGeometry();
          runtime.current.draw();
        }
        setNotice(errorMessage(error));
      }
    }, 200);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [ready, scanId, threshold]);

  return <div className="surface-stage">
    <div ref={host} className="absolute inset-0" aria-label="Interactive 3D surface" />
    {ready && <button className="fit-button" type="button" onClick={() => runtime.current?.fit()}>Fit view</button>}
    {(contextLost || notice) && <p className="stage-status" role="status">{contextLost ? "WebGL context lost. Waiting for recovery…" : notice}</p>}
    {ready && <span className="interaction-hint">Drag to orbit · Scroll to zoom</span>}
  </div>;
}
