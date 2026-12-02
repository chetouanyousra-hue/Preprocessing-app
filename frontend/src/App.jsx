import { useCallback, useEffect, useState } from "react";
import { api } from "./api.js";
import Sidebar from "./components/Sidebar.jsx";
import EdaTab from "./tabs/EdaTab.jsx";
import ExportTab from "./tabs/ExportTab.jsx";
import ImportTab from "./tabs/ImportTab.jsx";
import PreprocessTab from "./tabs/PreprocessTab.jsx";
import { DARK, LIGHT, Notice, ThemeContext } from "./ui.jsx";

// [id, libellé de la barre latérale, titre de la page, sous-titre]
const STEPS = [
  ["import", "Importation", "Importer et configurer", "Choisissez un fichier, le type d'apprentissage et la variable cible."],
  ["eda", "Analyse exploratoire", "Explorer les données", "Types, statistiques, valeurs manquantes, valeurs aberrantes et corrélations."],
  ["prep", "Preprocessing & cleaning", "Nettoyer et transformer", "Anomalies détectées, recommandations justifiées et choix variable par variable."],
  ["export", "Exécution & export", "Exécuter et exporter", "Application du pipeline, contrôles et téléchargement des fichiers."],
];

// Équilibrage des classes (onglet Export) : aucun par défaut.
const DEFAULT_RESAMPLING = { method: "none", sampling: "auto", k_neighbors: 5 };

// Thème : celui enregistré, sinon celui du système.
function initialTheme() {
  try {
    const saved = localStorage.getItem("theme");
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    /* stockage indisponible : on retombe sur le thème du système */
  }
  return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export default function App() {
  const [tab, setTab] = useState("import");
  const [theme, setTheme] = useState(initialTheme);
  const [dataset, setDataset] = useState(null);
  const [config, setConfig] = useState(null);
  const [recs, setRecs] = useState(null);
  const [recsError, setRecsError] = useState("");
  const [removeDup, setRemoveDup] = useState(false);
  const [result, setResult] = useState(null);
  const [resampling, setResampling] = useState(DEFAULT_RESAMPLING);

  // Les choix de traitement gardent un historique pour pouvoir annuler / rétablir.
  const [hist, setHist] = useState({ past: [], present: {}, future: [] });
  const choices = hist.present;
  const setChoices = useCallback(
    (next) => setHist((h) => ({ past: [...h.past.slice(-49), h.present], present: next, future: [] })),
    [],
  );
  const resetChoices = useCallback((next) => setHist({ past: [], present: next, future: [] }), []);
  const undo = useCallback(
    () => setHist((h) => (h.past.length ? { past: h.past.slice(0, -1), present: h.past[h.past.length - 1], future: [h.present, ...h.future] } : h)),
    [],
  );
  const redo = useCallback(
    () => setHist((h) => (h.future.length ? { past: [...h.past, h.present], present: h.future[0], future: h.future.slice(1) } : h)),
    [],
  );

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("theme", theme);
    } catch {
      /* ignoré */
    }
  }, [theme]);

  // Ctrl + Z / Ctrl + Y dans l'onglet Preprocessing (sans gêner la saisie dans un champ).
  useEffect(() => {
    function onKey(e) {
      if (tab !== "prep" || !(e.ctrlKey || e.metaKey)) return;
      const tag = e.target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      const k = e.key.toLowerCase();
      if (k === "z" && !e.shiftKey) { e.preventDefault(); undo(); }
      else if (k === "y" || (k === "z" && e.shiftKey)) { e.preventDefault(); redo(); }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [tab, undo, redo]);

  // Impression : on repasse temporairement en thème clair (papier).
  function printPage() {
    const previous = document.documentElement.dataset.theme;
    document.documentElement.dataset.theme = "light";
    window.print();
    document.documentElement.dataset.theme = previous;
  }

  function onUploaded(info) {
    setDataset(info);
    setConfig(null);
    setRecs(null);
    resetChoices({});
    setResult(null);
    setResampling(DEFAULT_RESAMPLING);
  }

  // Après la configuration : on charge les recommandations et on pré-remplit les choix avec elles.
  function onConfigured(cfg) {
    setConfig(cfg);
    setRecs(null);
    setRecsError("");
    setResult(null);
    setResampling(DEFAULT_RESAMPLING);
    setTab("eda");
    api.recommendations(dataset.dataset_id)
      .then((r) => {
        setRecs(r);
        resetChoices(Object.fromEntries(r.features.filter((f) => f.role === "feature").map((f) => [f.feature, { ...f.recommendation }])));
        setRemoveDup(r.recommend_remove_duplicates);
      })
      .catch((e) => setRecsError(e.message));
  }

  const ready = Boolean(dataset && config);
  const problem = config?.problem_type === "classification" ? "classification" : config?.problem_type === "regression" ? "régression" : null;

  const page = STEPS.find(([id]) => id === tab);

  return (
    <ThemeContext.Provider value={theme === "dark" ? DARK : LIGHT}>
      <div className="shell">
        <Sidebar
          steps={STEPS} tab={tab} onSelect={setTab} ready={ready} done={{ import: Boolean(config), export: Boolean(result) }}
          dataset={dataset} config={config} problem={problem}
          theme={theme} onToggleTheme={() => setTheme(theme === "dark" ? "light" : "dark")}
        />

        <main className="content">
          <header className="page-head">
            <h1>{page[2]}</h1>
            <p>{page[3]}</p>
          </header>
          {recsError && <Notice tone="error">{recsError}</Notice>}
          {tab === "import" && <ImportTab dataset={dataset} config={config} onUploaded={onUploaded} onConfigured={onConfigured} />}
          {tab === "eda" && ready && <EdaTab datasetId={dataset.dataset_id} config={config} />}
          {tab === "prep" && ready && (
            <PreprocessTab
              datasetId={dataset.dataset_id} config={config} recs={recs} choices={choices} setChoices={setChoices}
              removeDup={removeDup} setRemoveDup={setRemoveDup}
              undo={undo} redo={redo} canUndo={hist.past.length > 0} canRedo={hist.future.length > 0}
            />
          )}
          {tab === "export" && ready && (
            <ExportTab datasetId={dataset.dataset_id} config={config} choices={choices} removeDup={removeDup} result={result} setResult={setResult} onPrint={printPage}
              resampling={resampling} setResampling={setResampling} />
          )}
        </main>
      </div>
    </ThemeContext.Provider>
  );
}