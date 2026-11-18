import { useState } from "react";
import { api } from "./api.js";
import EdaTab from "./tabs/EdaTab.jsx";
import ExportTab from "./tabs/ExportTab.jsx";
import ImportTab from "./tabs/ImportTab.jsx";
import PreprocessTab from "./tabs/PreprocessTab.jsx";
import { Notice } from "./ui.jsx";

const TABS = [
  ["import", "Importation"],
  ["eda", "Analyse exploratoire"],
  ["prep", "Preprocessing & cleaning"],
  ["export", "Exécution & export"],
];

export default function App() {
  const [tab, setTab] = useState("import");
  const [dataset, setDataset] = useState(null);
  const [config, setConfig] = useState(null);
  const [recs, setRecs] = useState(null);
  const [recsError, setRecsError] = useState("");
  const [choices, setChoices] = useState({});
  const [removeDup, setRemoveDup] = useState(false);
  const [result, setResult] = useState(null);

  function onUploaded(info) {
    setDataset(info);
    setConfig(null);
    setRecs(null);
    setChoices({});
    setResult(null);
  }

  // Après la configuration : on charge les recommandations et on pré-remplit les choix avec elles.
  function onConfigured(cfg) {
    setConfig(cfg);
    setRecs(null);
    setRecsError("");
    setResult(null);
    setTab("eda");
    api.recommendations(dataset.dataset_id)
      .then((r) => {
        setRecs(r);
        setChoices(Object.fromEntries(r.features.filter((f) => f.role === "feature").map((f) => [f.feature, { ...f.recommendation }])));
        setRemoveDup(r.recommend_remove_duplicates);
      })
      .catch((e) => setRecsError(e.message));
  }

  const ready = Boolean(dataset && config);
  const problem = config?.problem_type === "classification" ? "classification" : config?.problem_type === "regression" ? "régression" : null;

  return (
    <div className="app">
      <header className="top">
        <div className="top-inner">
          <h1>Préparation des données</h1>
          {dataset && (
            <p className="context">
              <strong>{dataset.filename}</strong>
              {config && <> · {config.learning_type === "supervised" ? `supervisé, cible « ${config.target} »${problem ? ` (${problem})` : ""}` : "non supervisé"}</>}
            </p>
          )}
        </div>
        <nav className="steps" aria-label="Étapes">
          {TABS.map(([id, label], i) => (
            <button key={id} className={`step ${tab === id ? "on" : ""}`} onClick={() => setTab(id)} disabled={id !== "import" && !ready} aria-current={tab === id ? "step" : undefined}>
              <span className="step-n">{i + 1}</span>{label}
            </button>
          ))}
        </nav>
      </header>

      <main>
        {recsError && <Notice tone="error">{recsError}</Notice>}
        {tab === "import" && <ImportTab dataset={dataset} config={config} onUploaded={onUploaded} onConfigured={onConfigured} />}
        {tab === "eda" && ready && <EdaTab datasetId={dataset.dataset_id} config={config} />}
        {tab === "prep" && ready && (
          <PreprocessTab datasetId={dataset.dataset_id} config={config} recs={recs} choices={choices} setChoices={setChoices} removeDup={removeDup} setRemoveDup={setRemoveDup} />
        )}
        {tab === "export" && ready && (
          <ExportTab datasetId={dataset.dataset_id} config={config} choices={choices} removeDup={removeDup} result={result} setResult={setResult} />
        )}
      </main>
    </div>
  );
}
