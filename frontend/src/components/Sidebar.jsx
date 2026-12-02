import { APP_VERSION } from "../brand.js";
import { IconCheck, IconChart, IconDownload, IconMoon, IconSliders, IconSun, IconUpload } from "./Icons.jsx";
import { Brand } from "./Logo.jsx";

const ICONS = { import: IconUpload, eda: IconChart, prep: IconSliders, export: IconDownload };

// Barre latérale : marque, étapes, résumé du dataset, thème.
export default function Sidebar({ steps, tab, onSelect, ready, done, dataset, config, problem, theme, onToggleTheme }) {
  return (
    <aside className="sidebar">
      <Brand />

      <nav className="side-nav" aria-label="Étapes">
        <p className="side-label">Étapes</p>
        {steps.map(([id, label]) => {
          const Icon = ICONS[id];
          return (
            <button key={id} className={`nav-item ${tab === id ? "on" : ""}`} onClick={() => onSelect(id)}
                    disabled={id !== "import" && !ready} aria-current={tab === id ? "page" : undefined}>
              <span className="nav-icon"><Icon /></span>
              <span className="nav-text">{label}</span>
              {done[id] && <span className="nav-done" title="Terminé"><IconCheck /></span>}
            </button>
          );
        })}
      </nav>

      {dataset && (
        <div className="side-card">
          <p className="side-label">Jeu de données</p>
          <p className="side-file" title={dataset.filename}>{dataset.filename}</p>
          <p className="side-meta">{dataset.n_rows.toLocaleString("fr-FR")} lignes × {dataset.n_cols} colonnes</p>
          <p className="side-meta">
            {config
              ? config.learning_type === "supervised"
                ? `Supervisé · cible « ${config.target} »${problem ? ` (${problem})` : ""}`
                : "Non supervisé"
              : "Configuration à valider"}
          </p>
          {config?.learning_type === "supervised" && <p className="side-meta">Graine (random_state) : {config.random_state}</p>}
        </div>
      )}

      <div className="side-foot">
        <button className="btn side-theme" onClick={onToggleTheme} aria-pressed={theme === "dark"}>
          {theme === "dark" ? <IconSun /> : <IconMoon />}
          {theme === "dark" ? "Thème clair" : "Thème sombre"}
        </button>
        <p className="side-version">Version {APP_VERSION}</p>
      </div>
    </aside>
  );
}