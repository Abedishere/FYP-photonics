import { DetectResponse } from "./types";

const API_BASE = "";

export async function detectImage(file: File): Promise<DetectResponse> {
  const form = new FormData();
  form.append("file", file);

  const res = await fetch(`${API_BASE}/detect`, {
    method: "POST",
    body: form,
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Detection failed" }));
    throw new Error(err.detail || "Detection failed");
  }

  return res.json();
}
