export interface Scan {
  scan_id: string;
  dimensions: [number, number, number];
  spacing_mm: [number, number, number];
  modality: string;
  units: string;
  source: string;
  has_3d_extent: boolean;
  initial_slices?: [number, number, number];
  intensity_range: [number, number];
  window_level: number;
  window_width: number;
  threshold: number;
}

export async function api(url: string, options?: RequestInit) {
  const response = await fetch(url, { cache: "no-store", ...options });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `Request failed (${response.status}).`);
  }
  return response;
}

export const errorMessage = (error: unknown) =>
  error instanceof Error ? error.message : "An unexpected error occurred.";
