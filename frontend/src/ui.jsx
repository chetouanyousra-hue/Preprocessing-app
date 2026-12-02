// Petits composants et formateurs partagés.
import { createContext, useContext } from "react";

// Couleurs utilisées par les graphiques (le SVG ne lit pas toujours les variables CSS) : une palette par thème.
export const LIGHT = {
  accent: "#0A6B73",
  before: "#8795A0",
  warm: "#C45A14",
  grid: "#D3DBDD",
  text: "#5A6A71",
  boxFill: "#E1F0F1",
  cursor: "#E1F0F1",
  unknown: "rgba(135,149,160,0.25)",
  pos: "10,107,115",
  neg: "196,90,20",
  onHeat: "#FFFFFF",
  palette: ["#0A6B73", "#C45A14", "#5B5FA8", "#8A9A2B", "#A5271F", "#2D7A4D"],
};
export const DARK = {
  accent: "#4FB8C2",
  before: "#8FA0AA",
  warm: "#F08A4B",
  grid: "#2B3D45",
  text: "#9AABB2",
  boxFill: "#143C42",
  cursor: "#1E323A",
  unknown: "rgba(143,160,170,0.25)",
  pos: "79,184,194",
  neg: "240,138,75",
  onHeat: "#0B1A1D",
  palette: ["#4FB8C2", "#F08A4B", "#9A9DE0", "#B9C85A", "#FF8A80", "#6FD39A"],
};
export const COLORS = LIGHT;
export const ThemeContext = createContext(LIGHT);
export const useColors = () => useContext(ThemeContext);

export function fmt(v, digits = 2) {
  if (v === null || v === undefined) return "—";
  if (typeof v !== "number") return String(v);
  if (Number.isInteger(v)) return v.toLocaleString("fr-FR");
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e7 || a < 1e-3)) return v.toExponential(2);
  return v.toLocaleString("fr-FR", { maximumFractionDigits: digits });
}

export const pct = (v) => (v === null || v === undefined ? "—" : `${v.toFixed(1).replace(".", ",")} %`);

export function Tag({ tone = "neutral", children }) {
  return <span className={`tag tag-${tone}`}>{children}</span>;
}

export function Notice({ tone = "info", children }) {
  return (
    <div className={`notice notice-${tone}`} role={tone === "error" ? "alert" : undefined}>
      {children}
    </div>
  );
}

export function Loading({ children = "Chargement…" }) {
  return <p className="muted loading">{children}</p>;
}

// Lignes « libellé / valeur » résumant une variable selon son type.
export function statRows(f) {
  const s = f.stats || {};
  if (f.kind === "identifier" || f.kind === "constant")
    return [["Valeurs distinctes", fmt(s.n_unique)], ["Exemples", (s.examples || []).join(", ") || "—"], ["Lignes renseignées", fmt(s.count)]];
  if (f.kind === "numeric")
    return [
      ["Moyenne", fmt(s.mean)], ["Médiane", fmt(s.median)], ["Écart-type", fmt(s.std)],
      ["Min", fmt(s.min)], ["Q1", fmt(s.q1)], ["Q3", fmt(s.q3)], ["Max", fmt(s.max)],
      ["Asymétrie", fmt(s.skew)], ["Outliers (IQR)", `${fmt(s.n_outliers)} (${pct(s.pct_outliers)})`],
    ];
  if (f.kind === "datetime")
    return [["Du", String(s.min ?? "—").slice(0, 10)], ["Au", String(s.max ?? "—").slice(0, 10)], ["Dates invalides", fmt(s.n_invalid)]];
  if (f.kind === "time") return [["Heure min", fmt(s.min_hour)], ["Heure max", fmt(s.max_hour)]];
  return [
    ["Modalités", fmt(s.n_unique)], ["Plus fréquente", s.top ?? "—"],
    ["Part de la plus fréquente", pct(s.top_pct)], ["Modalités rares (< 1 %)", fmt(s.n_rare)],
  ];
}

export function StatList({ rows }) {
  return (
    <dl className="statlist">
      {rows.map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}