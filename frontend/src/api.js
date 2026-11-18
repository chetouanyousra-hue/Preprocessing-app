// Client HTTP minimal pour l'API FastAPI. Toutes les routes sont sous /api.
const BASE = "/api";

async function request(path, options) {
  const res = await fetch(BASE + path, options);
  if (!res.ok) {
    let message = res.statusText;
    try {
      const body = await res.json();
      message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* réponse non JSON : on garde le statut HTTP */
    }
    throw new Error(message);
  }
  return res.json();
}

const json = (method, body) => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  upload(file) {
    const form = new FormData();
    form.append("file", file);
    return request("/datasets", { method: "POST", body: form });
  },
  setConfig: (id, cfg) => request(`/datasets/${id}/config`, json("PUT", cfg)),
  eda: (id) => request(`/datasets/${id}/eda`),
  scatter: (id, x, y) => request(`/datasets/${id}/scatter?x=${encodeURIComponent(x)}&y=${encodeURIComponent(y)}`),
  recommendations: (id) => request(`/datasets/${id}/recommendations`),
  preview: (id, body) => request(`/datasets/${id}/preview`, json("POST", body)),
  apply: (id, body) => request(`/datasets/${id}/apply`, json("POST", body)),
  downloadUrl: (id, what, query = "") => `${BASE}/datasets/${id}/download/${what}${query}`,
};
