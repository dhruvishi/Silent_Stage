import type { ApiInfo, TranscribeResponse, TranslateResponse } from "./types";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new Error(`Can't reach the Silent Stage API at ${API_URL}. Is the backend running?`);
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* keep statusText */
    }
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export const getInfo = () => request<ApiInfo>("/api/info");

export const translateText = (text: string, speed: number) =>
  request<TranslateResponse>("/api/translate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, speed }),
  });

export const transcribeAudio = (file: Blob, filename: string, speed: number) => {
  const form = new FormData();
  form.append("file", file, filename);
  form.append("speed", String(speed));
  return request<TranscribeResponse>("/api/transcribe", { method: "POST", body: form });
};
