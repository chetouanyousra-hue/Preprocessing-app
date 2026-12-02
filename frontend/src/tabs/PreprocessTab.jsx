import { useEffect, useState } from "react";
import { api } from "../api.js";
import { BoxStrip, DistChart } from "../components/Charts.jsx";
import { Loading, Notice, StatList, Tag, fmt, pct, statRows, useColors } from "../ui.jsx";

const FIELDS = [
  ["normalize", "Nettoyage du texte"],
  ["impute", "Valeurs manquantes"],
  ["outliers", "Valeurs aberrantes"],
  ["transform", "Encodage / mise à l'échelle"],
];
const KIND = { numeric: "numérique", categorical: "catégorielle", datetime: "date", time: "heure", identifier: "identifiant", constant: "constante" };
const SEV = { critical: "bad", warning: "warn", info: "neutral" };

const norm = (c) => ({ action: c?.action ?? "keep", normalize: c?.normalize ?? "none", impute: c?.impute ?? "none", outliers: c?.outliers ?? "none", transform: c?.transform ?? "none" });
const same = (a, b) => JSON.stringify(norm(a)) === JSON.stringify(norm(b));
const NOTHING = { action: "keep", normalize: "none", impute: "none", outliers: "none", transform: "none" };

// Statut d'une variable : où en est le choix de l'utilisateur par rapport à la recommandation ?
function status(f, choice) {
  if (f.role === "target") return { label: "Cible", tone: "accent" };
  const c = norm(choice);
  if (c.action === "drop") return { label: "Supprimée", tone: "bad" };
  if (same(c, f.recommendation)) return { label: "Recommandation", tone: "ok" };
  if (same(c, NOTHING)) return { label: "Aucun traitement", tone: "neutral" };
  return { label: "Personnalisé", tone: "warn" };
}

// Étape 3 : pour chaque variable, anomalies, recommandation justifiée, choix libre et aperçu avant / après.
export default function PreprocessTab({ datasetId, config, recs, choices, setChoices, removeDup, setRemoveDup, undo, redo, canUndo, canRedo }) {
  const [selName, setSelName] = useState(null);
  const [prev, setPrev] = useState(null);
  const [col, setCol] = useState(null);
  const [query, setQuery] = useState("");
  const [onlyIssues, setOnlyIssues] = useState(false);

  useEffect(() => {
    if (recs && !selName) setSelName(recs.features[0]?.feature ?? null);
  }, [recs, selName]);

  const f = recs?.features.find((x) => x.feature === selName);
  const choice = f ? norm(choices[f.feature]) : null;
  const choiceKey = JSON.stringify(choice);

  // Aperçu recalculé (avec une courte attente) à chaque changement de variable ou de choix.
  useEffect(() => {
    if (!f || f.role === "target") { setPrev(null); return; }
    let alive = true;
    setPrev({ loading: true });
    const t = setTimeout(() => {
      api.preview(datasetId, { feature: f.feature, choice })
        .then((d) => { if (alive) { setPrev({ data: d }); setCol(Object.keys(d.after ?? {})[0] ?? null); } })
        .catch((e) => alive && setPrev({ error: e.message }));
    }, 250);
    return () => { alive = false; clearTimeout(t); };
  }, [datasetId, f?.feature, choiceKey]);

  if (!recs) return <Loading>Analyse des anomalies et calcul des recommandations…</Loading>;

  const labels = recs.labels;
  const setChoice = (patch) => setChoices({ ...choices, [f.feature]: { ...choice, ...patch } });
  const features = recs.features.filter((x) => x.role === "feature");

  // Récapitulatif : combien de variables sont dans chaque état.
  const tally = {};
  features.forEach((x) => { const l = status(x, choices[x.feature]).label; tally[l] = (tally[l] || 0) + 1; });
  const withIssues = features.filter((x) => x.anomalies.length > 0).length;

  // Liste filtrée + navigation au clavier (flèches haut / bas).
  const visible = recs.features.filter((x) => x.feature.toLowerCase().includes(query.trim().toLowerCase()) && (!onlyIssues || x.anomalies.length > 0));
  function onKeyNav(e) {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const i = visible.findIndex((x) => x.feature === selName);
    const j = Math.min(Math.max(i + (e.key === "ArrowDown" ? 1 : -1), 0), visible.length - 1);
    if (visible[j]) setSelName(visible[j].feature);
  }

  return (
    <div className="stack">
      <section className="toolbar">
        <div>
          <h2>Preprocessing & cleaning</h2>
          <p className="muted">
            Pour chaque variable : accepter la recommandation, choisir un autre traitement, ou ne rien appliquer.
            {config?.learning_type !== "unsupervised" && " Les paramètres appris (médiane, bornes, échelles…) le seront sur le jeu d'apprentissage uniquement."}
          </p>
        </div>
        <div className="actions">
          <button className="btn" onClick={undo} disabled={!canUndo} title="Annuler (Ctrl + Z)">Annuler</button>
          <button className="btn" onClick={redo} disabled={!canRedo} title="Rétablir (Ctrl + Y)">Rétablir</button>
          <button className="btn" onClick={() => setChoices(Object.fromEntries(features.map((x) => [x.feature, { ...x.recommendation }])))}>Tout accepter</button>
          <button className="btn" onClick={() => setChoices(Object.fromEntries(features.map((x) => [x.feature, { ...NOTHING }])))}>Ne rien appliquer</button>
        </div>
      </section>

      <div className="chips summary-bar" aria-label="Récapitulatif des choix">
        <span className="chip"><b>{features.length}</b> variables</span>
        <span className="chip"><b>{withIssues}</b> avec anomalies</span>
        {Object.entries(tally).map(([label, n]) => <span key={label} className="chip"><b>{n}</b> {label.toLowerCase()}</span>)}
      </div>

      {recs.dataset_anomalies.length > 0 && (
        <div className="stack tight">
          {recs.dataset_anomalies.map((a, i) => (
            <Notice key={i} tone={a.severity === "critical" ? "error" : a.severity === "warning" ? "warn" : "info"}>
              {a.detail}
              {a.type === "duplicates" && (
                <label className="inline-check">
                  <input type="checkbox" checked={removeDup} onChange={(e) => setRemoveDup(e.target.checked)} /> Supprimer les doublons
                </label>
              )}
            </Notice>
          ))}
        </div>
      )}

      <div className="master-detail">
        <div className="side">
          <input className="searchbox" type="search" placeholder="Filtrer les variables…" value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Filtrer les variables" />
          <label className="side-check"><input type="checkbox" checked={onlyIssues} onChange={(e) => setOnlyIssues(e.target.checked)} /> Avec anomalies seulement</label>
          <nav className="featlist" aria-label="Variables" onKeyDown={onKeyNav}>
            {visible.map((x) => {
              const st = status(x, choices[x.feature]);
              const worst = x.anomalies.some((a) => a.severity === "critical") ? "bad" : x.anomalies.some((a) => a.severity === "warning") ? "warn" : x.anomalies.length ? "neutral" : "ok";
              return (
                <button key={x.feature} className={`feat ${x.feature === selName ? "on" : ""}`} onClick={() => setSelName(x.feature)} aria-current={x.feature === selName}>
                  <span className={`dot dot-${worst}`} title={`${x.anomalies.length} anomalie(s)`} />
                  <span className="feat-name">{x.feature}<small>{x.role === "target" ? "variable cible" : KIND[x.kind]}</small></span>
                  <Tag tone={st.tone}>{st.label}</Tag>
                </button>
              );
            })}
            {visible.length === 0 && <p className="muted pad">Aucune variable ne correspond.</p>}
          </nav>
        </div>

        {f && (
          <div className="panel">
            <header className="panel-head">
              <h3>{f.feature}</h3>
              <span className="muted">{f.role === "target" ? `cible · ${f.problem_type === "classification" ? "classification" : "régression"}` : KIND[f.kind]} · {f.dtype}</span>
            </header>

            <div className="cols">
              <div>
                <h4>Anomalies détectées</h4>
                {f.anomalies.length === 0 ? <p className="muted">Aucune anomalie détectée.</p> : (
                  <ul className="anoms">
                    {f.anomalies.map((a, i) => <li key={i}><Tag tone={SEV[a.severity]}>{a.severity === "critical" ? "critique" : a.severity === "warning" ? "attention" : "info"}</Tag> {a.detail}</li>)}
                  </ul>
                )}
              </div>
              <div>
                <h4>Statistiques</h4>
                <StatList rows={[["Manquants", f.n_missing ? `${fmt(f.n_missing)} (${pct(f.pct_missing)})` : "aucun"], ...statRows(f)]} />
              </div>
            </div>

            <div className="reco">
              <h4>Recommandation</h4>
              {f.role === "target" ? null : (
                <p className="reco-line">{f.recommendation.action === "drop" ? "Supprimer la colonne" : describe(f.recommendation, labels)}</p>
              )}
              <ul className="why">{f.justification.map((j, i) => <li key={i}>{j}</li>)}</ul>
            </div>

            {f.role === "feature" && (
              <div className="choice">
                <h4>Votre choix</h4>
                <div className="actions">
                  <button className="btn" onClick={() => setChoices({ ...choices, [f.feature]: { ...f.recommendation } })} disabled={same(choice, f.recommendation)}>Appliquer la recommandation</button>
                  <button className="btn" onClick={() => setChoices({ ...choices, [f.feature]: { ...NOTHING } })} disabled={same(choice, NOTHING)}>Ne rien appliquer</button>
                  <button className="btn" onClick={() => setChoice({ action: choice.action === "drop" ? "keep" : "drop" })}>
                    {choice.action === "drop" ? "Conserver la colonne" : "Supprimer la colonne"}
                  </button>
                </div>
                {choice.action === "keep" && (
                  <div className="row">
                    {FIELDS.filter(([k]) => f.options[k]?.length).map(([k, title]) => (
                      <label className="field" key={k}>
                        {title}
                        <select value={choice[k]} onChange={(e) => setChoice({ [k]: e.target.value })}>
                          {f.options[k].map((o) => <option key={o} value={o}>{labels[k][o]}{o === f.recommendation[k] && o !== "none" ? " (recommandé)" : ""}</option>)}
                        </select>
                      </label>
                    ))}
                    {FIELDS.every(([k]) => !f.options[k]?.length) && <p className="muted">Aucun traitement disponible pour ce type de variable.</p>}
                  </div>
                )}
              </div>
            )}

            {f.role === "feature" && <BeforeAfter prev={prev} col={col} setCol={setCol} />}
          </div>
        )}
      </div>
    </div>
  );
}

function describe(rec, labels) {
  const parts = FIELDS.map(([k]) => (rec[k] !== "none" ? labels[k][rec[k]] : null)).filter(Boolean);
  return parts.length ? parts.join(" → ") : "Aucun traitement nécessaire";
}

function MiniStats({ d }) {
  const s = d.stats || {};
  const rows = d.kind === "numeric"
    ? [["Manquants", fmt(d.n_missing)], ["Moyenne", fmt(s.mean)], ["Écart-type", fmt(s.std)], ["Min", fmt(s.min)], ["Max", fmt(s.max)]]
    : [["Manquants", fmt(d.n_missing)], ["Modalités", fmt(d.n_unique)], ["Plus fréquente", s.top ?? "—"]];
  return <StatList rows={rows} />;
}

// Le cœur de l'écran : même variable, avant et après, côte à côte.
function BeforeAfter({ prev, col, setCol }) {
  const colors = useColors();
  if (!prev || prev.loading) return <Loading>Calcul de l'aperçu…</Loading>;
  if (prev.error) return <Notice tone="error">{prev.error}</Notice>;
  const d = prev.data;
  if (d.dropped) return <Notice tone="info">{d.message}</Notice>;
  const cols = Object.keys(d.after);
  const after = d.after[col] ?? d.after[cols[0]];
  const afterMissing = Object.values(d.after).reduce((a, c) => a + c.n_missing, 0);
  const showMissing = d.n_output_columns <= 6;
  return (
    <div className="ba">
      <h4>Effet du traitement <span className="muted light">({d.fit_on})</span></h4>
      <p className="ba-desc">{d.description}</p>
      <div className="chips">
        {showMissing && <Tag tone={d.before.n_missing > 0 && afterMissing === 0 ? "ok" : "neutral"}>Manquants {fmt(d.before.n_missing)} → {fmt(afterMissing)}</Tag>}
        <Tag tone="neutral">Colonnes 1 → {fmt(d.n_output_columns)}</Tag>
      </div>
      <div className="ba-grid">
        <div className="ba-side before">
          <span className="ba-label">Avant</span>
          <DistChart dist={d.before.distribution} color={colors.before} height={170} />
          {d.before.kind === "numeric" && <BoxStrip stats={d.before.stats} />}
          <MiniStats d={d.before} />
        </div>
        <div className="ba-side after">
          <span className="ba-label">Après{d.n_output_columns > 1 ? ` · ${d.n_output_columns} colonnes` : ""}</span>
          {cols.length > 1 && (
            <select className="ba-col" value={col ?? ""} onChange={(e) => setCol(e.target.value)} aria-label="Colonne produite">
              {cols.map((c) => <option key={c}>{c}</option>)}
            </select>
          )}
          {after ? (
            <>
              <DistChart dist={after.distribution} color={colors.accent} height={cols.length > 1 ? 140 : 170} />
              {after.kind === "numeric" && <BoxStrip stats={after.stats} />}
              <MiniStats d={after} />
            </>
          ) : <p className="muted">Aucune colonne produite.</p>}
        </div>
      </div>
      {d.rows_removed > 0 && <Notice tone="warn">{d.rows_removed} ligne(s) supprimée(s) par ce choix.</Notice>}
      {Object.keys(d.learned || {}).length > 0 && (
        <p className="muted learned">Paramètres appris : {Object.entries(d.learned).map(([k, v]) => `${k.replaceAll("_", " ")} = ${Array.isArray(v) ? v.join(", ") : fmt(v, 4)}`).join(" · ")}</p>
      )}
      {d.n_output_columns > 6 && <p className="muted">Les 6 premières des {d.n_output_columns} colonnes produites sont affichées.</p>}
    </div>
  );
}