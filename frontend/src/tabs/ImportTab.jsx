import { useState } from "react";
import { api } from "../api.js";
import { Notice, Tag } from "../ui.jsx";

const KIND = { numeric: "numérique", categorical: "catégorielle", datetime: "date", time: "heure", identifier: "identifiant", constant: "constante" };

// Étape 1 : importer un fichier, choisir le type d'apprentissage et la cible.
export default function ImportTab({ dataset, config, onUploaded, onConfigured }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [learning, setLearning] = useState(config?.learning_type ?? "supervised");
  const [target, setTarget] = useState(config?.target ?? "");
  const [testSize, setTestSize] = useState(config?.test_size ?? 0.2);
  const [seed, setSeed] = useState(String(config?.random_state ?? 42));

  async function pickFile(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    setError("");
    try {
      const info = await api.upload(file);
      setTarget("");
      onUploaded(info);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
      e.target.value = "";
    }
  }

  async function validate() {
    setError("");
    if (learning === "supervised" && !target) {
      setError("Choisissez la variable cible, ou passez en apprentissage non supervisé.");
      return;
    }
    const randomState = Number(seed);
    if (!Number.isInteger(randomState) || randomState < 0 || randomState > 4294967295) {
      setError("La graine aléatoire doit être un entier entre 0 et 4 294 967 295.");
      return;
    }
    setBusy(true);
    try {
      const cfg = { learning_type: learning, target: learning === "supervised" ? target : null, test_size: testSize, random_state: randomState };
      const res = await api.setConfig(dataset.dataset_id, cfg);
      onConfigured({ ...cfg, problem_type: res.problem_type });
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="stack">
      <section>
        <h2>Importer un dataset</h2>
        <label className="dropzone">
          <input type="file" accept=".csv,.tsv,.txt,.xlsx,.xlsm" onChange={pickFile} disabled={busy} />
          <strong>{busy ? "Lecture du fichier…" : "Choisir un fichier CSV ou Excel"}</strong>
          <span className="muted">.csv, .xlsx — 50 Mo maximum. Le séparateur et l'encodage sont détectés automatiquement.</span>
        </label>
        {error && <Notice tone="error">{error}</Notice>}
      </section>

      {dataset && (
        <>
          <section>
            <h2>
              {dataset.filename} <span className="muted light">— {dataset.n_rows.toLocaleString("fr-FR")} lignes × {dataset.n_cols} colonnes</span>
            </h2>
            <div className="table-scroll">
              <table className="data">
                <thead>
                  <tr>
                    {dataset.columns.map((c) => (
                      <th key={c.name}>
                        {c.name}
                        <small>{KIND[c.kind] ?? c.kind}</small>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {dataset.preview.map((row, i) => (
                    <tr key={i}>
                      {dataset.columns.map((c) => (
                        <td key={c.name} className={row[c.name] === null ? "null" : ""}>{row[c.name] === null ? "manquant" : String(row[c.name])}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="muted">Aperçu des 10 premières lignes. Le type affiché est détecté automatiquement.</p>
          </section>

          <section className="config">
            <h2>Configuration</h2>
            <fieldset>
              <legend>Type d'apprentissage</legend>
              <label className="radio">
                <input type="radio" name="learning" checked={learning === "supervised"} onChange={() => setLearning("supervised")} />
                Supervisé <span className="muted">— on prédit une variable cible</span>
              </label>
              <label className="radio">
                <input type="radio" name="learning" checked={learning === "unsupervised"} onChange={() => setLearning("unsupervised")} />
                Non supervisé <span className="muted">— pas de cible, pas de découpage train/test</span>
              </label>
            </fieldset>

            {learning === "supervised" && (
              <div className="row">
                <label className="field">
                  Variable cible
                  <select value={target} onChange={(e) => setTarget(e.target.value)}>
                    <option value="">Choisir…</option>
                    {dataset.columns.map((c) => (
                      <option key={c.name} value={c.name}>{c.name}</option>
                    ))}
                  </select>
                </label>
                <label className="field">
                  Part du jeu de test : {Math.round(testSize * 100)} %
                  <input type="range" min="0.1" max="0.4" step="0.05" value={testSize} onChange={(e) => setTestSize(Number(e.target.value))} />
                </label>
                <label className="field">
                  Graine aléatoire (random_state)
                  <span className="seed-row">
                    <input type="number" min="0" max="4294967295" step="1" value={seed} onChange={(e) => setSeed(e.target.value)} />
                    <button type="button" className="btn" onClick={() => setSeed(String(Math.floor(Math.random() * 1000000)))}>Aléatoire</button>
                  </span>
                  <small>Même graine = même découpage train / test et mêmes lignes SMOTE : résultats reproductibles.</small>
                </label>
              </div>
            )}
            {learning === "unsupervised" && <p className="muted">Toutes les lignes servent à ajuster les transformations.</p>}

            <div className="actions">
              <button className="btn primary" onClick={validate} disabled={busy}>Valider la configuration</button>
              {config && <Tag tone="ok">Configuration enregistrée</Tag>}
            </div>
          </section>
        </>
      )}
    </div>
  );
}
