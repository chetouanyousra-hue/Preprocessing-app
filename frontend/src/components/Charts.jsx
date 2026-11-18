import { useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis,
} from "recharts";
import { COLORS, fmt } from "../ui.jsx";

const short = (s) => (String(s).length > 12 ? String(s).slice(0, 11) + "…" : s);

// Histogramme (variable numérique) ou diagramme en barres (catégorielle) à partir de { type, items }.
export function DistChart({ dist, color = COLORS.accent, height = 200 }) {
  if (!dist || !dist.items || dist.items.length === 0) return <p className="muted">Rien à tracer.</p>;
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={dist.items} margin={{ top: 8, right: 8, bottom: 0, left: 0 }} barCategoryGap={dist.type === "numeric" ? 1 : 6}>
        <CartesianGrid vertical={false} stroke={COLORS.grid} />
        <XAxis dataKey="label" tick={{ fontSize: 11 }} interval="preserveStartEnd" tickFormatter={short} />
        <YAxis tick={{ fontSize: 11 }} width={36} allowDecimals={false} />
        <Tooltip formatter={(v) => [fmt(v), "Lignes"]} cursor={{ fill: "#E1F0F1" }} />
        <Bar dataKey="count" fill={color} isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  );
}

// Barres horizontales : un pourcentage (ou un effectif) par variable.
export function RankChart({ data, valueKey, nameKey = "feature", unit = "%", color = COLORS.accent }) {
  const rows = data.filter((d) => d[valueKey] > 0).sort((a, b) => b[valueKey] - a[valueKey]).slice(0, 15);
  if (!rows.length) return <p className="muted">Aucune valeur à signaler.</p>;
  return (
    <ResponsiveContainer width="100%" height={Math.max(120, rows.length * 26 + 30)}>
      <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 16, bottom: 0, left: 8 }}>
        <CartesianGrid horizontal={false} stroke={COLORS.grid} />
        <XAxis type="number" tick={{ fontSize: 11 }} />
        <YAxis type="category" dataKey={nameKey} tick={{ fontSize: 12 }} width={130} tickFormatter={short} />
        <Tooltip formatter={(v) => [`${fmt(v)} ${unit}`, ""]} cursor={{ fill: "#E1F0F1" }} />
        <Bar dataKey={valueKey} fill={color} isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  );
}

// Matrice de corrélation : teal = positive, orange = négative, intensité = |r|.
export function CorrHeatmap({ corr }) {
  const [hover, setHover] = useState(null);
  const { columns = [], matrix = [] } = corr || {};
  if (matrix.length < 2) return <p className="muted">Il faut au moins deux variables numériques.</p>;
  const bg = (r) => (r === null ? "#EEF1F1" : r >= 0 ? `rgba(10,107,115,${Math.min(r, 1)})` : `rgba(196,90,20,${Math.min(-r, 1)})`);
  const showValues = columns.length <= 8;
  return (
    <div>
      <div className="heat-scroll">
        <div className="heat" style={{ gridTemplateColumns: `minmax(90px,auto) repeat(${columns.length}, minmax(34px,1fr))` }}>
          <span />
          {columns.map((c) => (
            <span key={c} className="heat-col" title={c}>{short(c)}</span>
          ))}
          {matrix.map((row, i) => (
            <div key={columns[i]} className="heat-row">
              <span className="heat-label" title={columns[i]}>{short(columns[i])}</span>
              {row.map((r, j) => (
                <span
                  key={j}
                  className="heat-cell"
                  style={{ background: bg(r), color: r !== null && Math.abs(r) > 0.5 ? "#fff" : "inherit" }}
                  onMouseEnter={() => setHover({ a: columns[i], b: columns[j], r })}
                  onMouseLeave={() => setHover(null)}
                  tabIndex={0}
                  onFocus={() => setHover({ a: columns[i], b: columns[j], r })}
                  aria-label={`${columns[i]} et ${columns[j]} : ${r === null ? "non calculable" : r.toFixed(2)}`}
                >
                  {showValues && r !== null ? r.toFixed(2) : ""}
                </span>
              ))}
            </div>
          ))}
        </div>
      </div>
      <p className="muted heat-readout" aria-live="polite">
        {hover ? `${hover.a} × ${hover.b} : r = ${hover.r === null ? "—" : hover.r.toFixed(3)}` : "Survolez une case pour lire la corrélation."}
      </p>
    </div>
  );
}

// Nuage de points, coloré selon la cible si c'est une classification.
export function ScatterView({ data }) {
  if (!data) return null;
  if (!data.points.length) return <p className="muted">Pas de points communs à afficher.</p>;
  const groups = data.group_by ? [...new Set(data.points.map((p) => p.group))] : [null];
  return (
    <ResponsiveContainer width="100%" height={320}>
      <ScatterChart margin={{ top: 10, right: 16, bottom: 20, left: 0 }}>
        <CartesianGrid stroke={COLORS.grid} />
        <XAxis type="number" dataKey="x" name={data.x} tick={{ fontSize: 11 }} label={{ value: data.x, position: "bottom", fontSize: 12 }} />
        <YAxis type="number" dataKey="y" name={data.y} tick={{ fontSize: 11 }} width={60} />
        <Tooltip cursor={{ strokeDasharray: "3 3" }} />
        {data.group_by && <Legend verticalAlign="top" height={24} />}
        {groups.map((g, i) => (
          <Scatter
            key={String(g)}
            name={g === null ? "Observations" : `${data.group_by} = ${g}`}
            data={g === null ? data.points : data.points.filter((p) => p.group === g)}
            fill={COLORS.palette[i % COLORS.palette.length]}
            fillOpacity={0.6}
            isAnimationActive={false}
          />
        ))}
      </ScatterChart>
    </ResponsiveContainer>
  );
}
