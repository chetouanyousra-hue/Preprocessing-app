import { useEffect, useState } from "react";
import { api } from "../api.js";
import { BoxStrip, CorrHeatmap, DistChart, RankChart, ScatterView } from "../components/Charts.jsx";
import { Loading, Notice, StatList, Tag, fmt, pct, statRows } from "../ui.jsx";

const KIND = { numeric: "Numérique", categorical: "Catégorielle", datetime: "Date", time: "Heure", identifier: "Identifiant", constant: "Constante" };
const GROUPS = [
  ["all", "Toutes"],
  ["numeric", "Numériques"],
  ["categorical", "Catégorielles"],
  ["temporal", "Dates et heures"],
  ["other", "Identifiants et constantes"],
];
const groupOf = (k) => (k === "numeric" ? "numeric" : k === "categorical" ? "categorical" : k === "datetime" || k === "time" ? "temporal" : "other");

// Étape 2 : explorer toutes les variables, leurs statistiques, manquants, outliers et corrélations.
export default function EdaTab({ datasetId, config }) {
  const [eda, setEda] = useState(null);
  const [error, setError] = useState("");
  const [selected, setSelected] = useState(null);
  const [group, setGroup] = useState("all");
  const [onlyMissing, setOnlyMissing] = useState(false);
  const [xy, setXy] = useState({ x: "", y: "" });
  const [scatter, setScatter] = useState(null);

  useEffect(() => {
    let alive = true;
    setEda(null);
    setError("");
    api.eda(datasetId)
      .then((d) => {
        if (!alive) return;
        setEda(d);
        setSelected(d.features[0]?.name ?? null);
        const nums = d.features.filter((f) => f.kind === "numeric").map((f) => f.name);
        setXy({ x: nums[0] ?? "", y: nums[1] ?? nums[0] ?? "" });
      })
      .catch((e) => alive && setError(e.message));
    return () => { alive = false; };
  }, [datasetId, config?.target, config?.learning_type]);

  useEffect(() => {
    if (!xy.x || !xy.y) return;
    let alive = true;
    api.scatter(datasetId, xy.x, xy.y).then((d) => alive && setScatter(d)).catch(() => alive && setScatter(null));
    return () => { alive = false; };
  }, [datasetId, xy.x, xy.y, config?.target]);

  if (error) return <Notice tone="error">{error}</Notice>;
  if (!eda) return <Loading>Analyse du dataset…</Loading>;

  const { summary: s } = eda;
  const feature = eda.features.find((f) => f.name === selected);
  const numeric = eda.features.filter((f) => f.kind === "numeric").map((f) => f.name);
  const rows = eda.features.filter((f) => (group === "all" || groupOf(f.kind) === group) && (!onlyMissing || f.n_missing > 0));

  // Cible de classification : on montre l'équilibre des classes.
  const target = eda.features.find((f) => f.role === "target");
  const classes = target && target.distribution.type === "categorical" && target.distribution.items.length >= 2 && target.distribution.items.length <= 20 ? target.distribution.items : null;
  const total = classes ? classes.reduce((a, c) => a + c.count, 0) : 0;
  const minority = classes && total ? (Math.min(...classes.map((c) => c.count)) / total) * 100 : null;

  return (
    <div className="stack">
      <section>
        <h2>Vue d'ensemble</h2>
        <div className="kpis">
          <div><b>{fmt(s.n_rows)}</b><span>lignes</span></div>
          <div><b>{fmt(s.n_cols)}</b><span>colonnes</span></div>
          <div className={s.n_duplicates ? "alert" : ""}><b>{fmt(s.n_duplicates)}</b><span>lignes dupliquées</span></div>
          <div className={s.n_missing_cells ? "alert" : ""}><b>{fmt(s.n_missing_cells)}</b><span>cellules manquantes ({pct(s.pct_missing_cells)})</span></div>
          <div className={s.n_rows_with_missing ? "alert" : ""}><b>{fmt(s.n_rows_with_missing)}</b><span>lignes avec au moins un manquant</span></div>
        </div>
        {s.n_duplicates_excl_ids > 0 && s.n_duplicates_excl_ids !== s.n_duplicates && (
          <Notice tone="warn">{s.n_duplicates_excl_ids} ligne(s) sont identiques une fois les identifiants ignorés : doublons possibles sous un autre identifiant.</Notice>
        )}
      </section>

      {classes && (
        <section className="two target-box">
          <div>
            <h2>Variable cible : {target.name}</h2>
            <p className="muted">Répartition des classes à prédire.</p>
            <div className="chips">
              {classes.map((c) => <span key={c.label} className="chip"><b>{c.label}</b> {fmt(c.count)} · {pct((c.count / total) * 100)}</span>)}
            </div>
            {minority !== null && minority < 10 && (
              <Notice tone="warn">Classes déséquilibrées : la classe minoritaire ne représente que {pct(minority)}. Le découpage sera stratifié ; évaluez le modèle avec le rappel et le F1-score plutôt qu'avec l'accuracy seule.</Notice>
            )}
          </div>
          <DistChart dist={target.distribution} height={170} />
        </section>
      )}

      <section>
        <h2>Variables</h2>
        <div className="filters">
          <div className="chips" role="group" aria-label="Filtrer par type">
            {GROUPS.map(([id, label]) => (
              <button key={id} className={`chip ${group === id ? "on" : ""}`} onClick={() => setGroup(id)} aria-pressed={group === id}>{label}</button>
            ))}
          </div>
          <label><input type="checkbox" checked={onlyMissing} onChange={(e) => setOnlyMissing(e.target.checked)} /> Avec valeurs manquantes seulement</label>
          <span className="muted">{rows.length} variable(s)</span>
        </div>
        <div className="split">
          <div className="table-scroll tall">
            <table className="data selectable">
              <thead>
                <tr><th>Variable</th><th>Type</th><th>Manquants</th><th>Distinctes</th><th>Moyenne</th><th>Médiane</th><th>Écart-type</th><th>Min</th><th>Max</th><th>Outliers</th></tr>
              </thead>
              <tbody>
                {rows.map((f) => (
                  <tr key={f.name} className={f.name === selected ? "on" : ""} onClick={() => setSelected(f.name)} tabIndex={0}
                      onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && setSelected(f.name)} aria-selected={f.name === selected}>
                    <td className="strong">{f.name}{f.role === "target" && <Tag tone="accent">cible</Tag>}</td>
                    <td>{KIND[f.kind]}</td>
                    <td className={f.n_missing ? "warn-text" : ""}>{f.n_missing ? pct(f.pct_missing) : "—"}</td>
                    <td className="num">{fmt(f.n_unique)}</td>
                    <td className="num">{f.kind === "numeric" ? fmt(f.stats.mean) : ""}</td>
                    <td className="num">{f.kind === "numeric" ? fmt(f.stats.median) : ""}</td>
                    <td className="num">{f.kind === "numeric" ? fmt(f.stats.std) : ""}</td>
                    <td className="num">{f.kind === "numeric" ? fmt(f.stats.min) : ""}</td>
                    <td className="num">{f.kind === "numeric" ? fmt(f.stats.max) : ""}</td>
                    <td className="num">{f.kind === "numeric" && f.stats.n_outliers ? fmt(f.stats.n_outliers) : ""}</td>
                  </tr>
                ))}
                {rows.length === 0 && <tr><td colSpan="10" className="muted">Aucune variable ne correspond à ce filtre.</td></tr>}
              </tbody>
            </table>
          </div>
          {feature && (
            <div className="detail">
              <h3>{feature.name}</h3>
              <p className="muted">{KIND[feature.kind]} · type pandas {feature.dtype}</p>
              {feature.kind === "identifier" || feature.kind === "constant" ? (
                <p className="idnote">
                  {feature.kind === "identifier"
                    ? `Identifiant : ${fmt(feature.n_unique)} valeurs distinctes sur ${fmt(s.n_rows)} lignes. Il n'y a pas de distribution à étudier, et la variable sera exclue des prédicteurs.`
                    : "Constante : une seule valeur sur toutes les lignes, donc aucune information pour un modèle."}
                </p>
              ) : (
                <>
                  <DistChart dist={feature.distribution} height={190} />
                  {feature.kind === "numeric" && <BoxStrip stats={feature.stats} />}
                </>
              )}
              <StatList rows={statRows(feature)} />
            </div>
          )}
        </div>
      </section>

      <section className="two">
        <div>
          <h2>Valeurs manquantes</h2>
          <p className="muted">Part de lignes sans valeur, par variable.</p>
          <RankChart data={eda.missing} valueKey="pct" unit="%" color="#C45A14" />
        </div>
        <div>
          <h2>Outliers</h2>
          <p className="muted">Valeurs hors de [Q1 − 1,5 × IQR ; Q3 + 1,5 × IQR].</p>
          <RankChart data={eda.outliers} valueKey="n" nameKey="feature" unit="valeurs" />
        </div>
      </section>

      <section>
        <h2>Corrélations</h2>
        <p className="muted">Corrélation de Pearson entre variables numériques.</p>
        <CorrHeatmap corr={eda.correlations} />
        {eda.correlations.high_pairs.length > 0 && (
          <Notice tone="warn">
            Corrélations fortes (|r| ≥ 0,9) : {eda.correlations.high_pairs.map((p) => `${p.a} × ${p.b} (${p.r.toFixed(2)})`).join(", ")}.
          </Notice>
        )}
      </section>

      {numeric.length >= 1 && (
        <section>
          <h2>Relation entre deux variables</h2>
          <div className="row">
            <label className="field">Axe X
              <select value={xy.x} onChange={(e) => setXy({ ...xy, x: e.target.value })}>{numeric.map((n) => <option key={n}>{n}</option>)}</select>
            </label>
            <label className="field">Axe Y
              <select value={xy.y} onChange={(e) => setXy({ ...xy, y: e.target.value })}>{numeric.map((n) => <option key={n}>{n}</option>)}</select>
            </label>
          </div>
          <ScatterView data={scatter} />
        </section>
      )}
    </div>
  );
}