import { useState } from "react";
import { api } from "../api.js";
import { DistChart } from "../components/Charts.jsx";
import { Notice, Tag, fmt, useColors } from "../ui.jsx";

const toItems = (counts) => Object.entries(counts).map(([label, count]) => ({ label, count }));

// Étape 4 : exécuter le pipeline, contrôler le résultat, télécharger les fichiers.
export default function ExportTab({ datasetId, config, choices, removeDup, result, setResult, onPrint, resampling, setResampling }) {
  const colors = useColors();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function run() {
    setBusy(true);
    setError("");
    try {
      setResult(await api.apply(datasetId, { choices, remove_duplicates: removeDup, resampling: canResample ? resampling : { method: "none" } }));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  const s = result?.summary;
  // SMOTE n'a de sens que pour une classification supervisée.
  const canResample = config.learning_type === "supervised" && config.problem_type === "classification";
  const rs = s?.resampling;
  return (
    <div className="stack">
      <section>
        <h2>Appliquer les transformations</h2>
        <p className="muted">
          Les choix de l'onglet précédent sont exécutés dans l'ordre : opérations sans état → découpage → apprentissage sur le train → transformation du train et du test.
        </p>
        {canResample && (
          <fieldset className="resample">
            <legend>Équilibrage des classes (jeu d'apprentissage uniquement)</legend>
            <label className="radio">
              <input type="radio" name="resample" checked={resampling.method === "none"} onChange={() => setResampling({ ...resampling, method: "none" })} /> Aucun
            </label>
            <label className="radio">
              <input type="radio" name="resample" checked={resampling.method === "smote"} onChange={() => setResampling({ ...resampling, method: "smote" })} /> SMOTE
              <span className="muted"> — crée des exemples synthétiques de la classe minoritaire</span>
            </label>
            {resampling.method === "smote" && (
              <div className="row">
                <label className="field">
                  Objectif d'équilibre
                  <select value={String(resampling.sampling)} onChange={(e) => setResampling({ ...resampling, sampling: e.target.value === "auto" ? "auto" : Number(e.target.value) })}>
                    <option value="auto">Parité (autant d'exemples dans chaque classe)</option>
                    <option value="0.5">Ratio 0,5 (2 classes seulement)</option>
                    <option value="0.75">Ratio 0,75 (2 classes seulement)</option>
                  </select>
                </label>
                <label className="field">
                  Voisins (k_neighbors)
                  <input type="number" min="1" max="50" value={resampling.k_neighbors}
                         onChange={(e) => setResampling({ ...resampling, k_neighbors: Math.max(1, Math.min(50, Number(e.target.value) || 5)) })} />
                </label>
              </div>
            )}
            <p className="muted">SMOTE ne touche jamais le jeu de test. Graine utilisée : <b>{config.random_state}</b> (modifiable dans « Importation »).</p>
          </fieldset>
        )}
        <div className="actions">
          <button className="btn primary" onClick={run} disabled={busy}>{busy ? "Calcul en cours…" : result ? "Recalculer" : "Appliquer et générer les fichiers"}</button>
        </div>
        {error && <Notice tone="error">{error}</Notice>}
      </section>

      {result && (
        <>
          <section>
            <h2>Résultat</h2>
            <div className="kpis">
              <div><b>{fmt(s.n_rows_input)}</b><span>lignes en entrée</span></div>
              <div><b>{s.train_shape.join(" × ")}</b><span>{config.learning_type === "supervised" ? "train (lignes × colonnes)" : "dataset transformé"}</span></div>
              {s.test_shape && <div><b>{s.test_shape.join(" × ")}</b><span>test (lignes × colonnes)</span></div>}
              <div className={s.nan_remaining ? "alert" : ""}><b>{fmt(s.nan_remaining)}</b><span>valeurs manquantes restantes</span></div>
            </div>
            <Notice tone="ok"><strong>Pas de fuite de données.</strong> {s.leakage_note}{s.stratified && " Le découpage est stratifié sur la cible."}</Notice>
            {s.row_operations.duplicates_removed > 0 && <Notice tone="info">{s.row_operations.duplicates_removed} doublon(s) supprimé(s).</Notice>}
            {s.row_operations.rows_dropped_missing_target > 0 && <Notice tone="info">{s.row_operations.rows_dropped_missing_target} ligne(s) sans valeur pour la cible supprimée(s).</Notice>}
            {Object.entries(s.row_operations.rows_dropped_by_feature).filter(([, n]) => n > 0).map(([k, n]) => <Notice key={k} tone="info">{n} ligne(s) supprimée(s) car « {k} » est manquant.</Notice>)}
            {s.warnings.map((w, i) => <Notice key={i} tone="warn">{w}</Notice>)}
          </section>
          {rs && rs.method === "smote" && (
            <section>
              <h2>Équilibrage des classes (SMOTE)</h2>
              <Notice tone="ok">
                SMOTE a ajouté <strong>{fmt(rs.n_synthetic)}</strong> ligne(s) synthétique(s) au train ({fmt(rs.n_before)} → {fmt(rs.n_after)} lignes).
                Le test reste inchangé. Paramètres : k_neighbors = {rs.k_neighbors}, {rs.sampling === "auto" ? "parité" : `ratio ${rs.sampling}`}, random_state = {rs.random_state}.
              </Notice>
              <div className="ba-grid">
                <div className="ba-side before">
                  <span className="ba-label">Train avant SMOTE</span>
                  <DistChart dist={{ type: "categorical", items: toItems(rs.classes_before) }} color={colors.before} height={150} />
                </div>
                <div className="ba-side after">
                  <span className="ba-label">Train après SMOTE</span>
                  <DistChart dist={{ type: "categorical", items: toItems(rs.classes_after) }} color={colors.accent} height={150} />
                </div>
              </div>
            </section>
          )}

          <section>
            <h2>Téléchargements</h2>
            <div className="actions wrap">
              <a className="btn primary" href={api.downloadUrl(datasetId, "dataset", "?part=train")}>{config.learning_type === "supervised" ? "Train (CSV)" : "Dataset transformé (CSV)"}</a>
              {result.has_test && <a className="btn primary" href={api.downloadUrl(datasetId, "dataset", "?part=test")}>Test (CSV)</a>}
              {result.has_test && <a className="btn" href={api.downloadUrl(datasetId, "dataset", "?part=all")}>Train + test (CSV, colonne « split »)</a>}
              <a className="btn" href={api.downloadUrl(datasetId, "report")}>Rapport Excel par feature</a>
              <a className="btn" href={api.downloadUrl(datasetId, "pipeline")}>Préprocesseur ajusté (.joblib)</a>
              <button className="btn" onClick={onPrint}>Imprimer / enregistrer en PDF</button>
            </div>
          </section>

          <section>
            <h2>Traitements réellement appliqués</h2>
            <div className="table-scroll">
              <table className="data">
                <thead><tr><th>Variable</th><th>Type</th><th>Traitement appliqué</th><th>Colonnes produites</th></tr></thead>
                <tbody>
                  {Object.entries(result.applied).map(([name, a]) => (
                    <tr key={name}>
                      <td className="strong">{name}</td>
                      <td>{a.kind === "target" ? <Tag tone="accent">cible</Tag> : a.kind}</td>
                      <td>{a.applied}</td>
                      <td className="small">{a.output_columns.length ? (a.output_columns.length > 6 ? `${a.output_columns.slice(0, 6).join(", ")} … (+${a.output_columns.length - 6})` : a.output_columns.join(", ")) : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section>
            <h2>Aperçu du dataset transformé</h2>
            <div className="table-scroll">
              <table className="data">
                <thead><tr>{result.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
                <tbody>
                  {result.preview_train.map((row, i) => (
                    <tr key={i}>{result.columns.map((c) => <td key={c} className="num">{typeof row[c] === "number" ? fmt(row[c], 3) : String(row[c] ?? "")}</td>)}</tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}