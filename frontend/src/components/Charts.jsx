import { useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis,
} from "recharts";
import { fmt, pct, useColors } from "../ui.jsx";

const short = (s) => (String(s).length > 12 ? String(s).slice(0, 11) + "…" : s);

// Infobulle : effectif et part du total.
function ShareTooltip({ active, payload, label, total }) {
  if (!active || !payload || !payload.length) return null;
  const count = payload[0].value;
  return (
    <div className="tip">
      <strong>{label}</strong>
      <span>{fmt(count)} lignes{total ? ` · ${pct((count / total) * 100)}` : ""}</span>
    </div>
  );
}

// Histogramme (variable numérique) ou diagramme en barres (catégorielle) à partir de { type, items }.
export function DistChart({ dist, color, height = 200 }) {
  const colors = useColors();
  if (!dist || !dist.items || dist.items.length === 0) return <p className="muted">Rien à tracer.</p>;
  const total = dist.items.reduce((a, b) => a + b.count, 0);
  const tick = { fontSize: 11, fill: colors.text };
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={dist.items} margin={{ top: 8, right: 8, bottom: 0, left: 0 }} barCategoryGap={dist.type === "numeric" ? 1 : 6}>
        <CartesianGrid vertical={false} stroke={colors.grid} />
        <XAxis dataKey="label" tick={tick} interval="preserveStartEnd" tickFormatter={short} />
        <YAxis tick={tick} width={36} allowDecimals={false} />
        <Tooltip content={<ShareTooltip total={total} />} cursor={{ fill: colors.cursor }} />
        <Bar dataKey="count" fill={color ?? colors.accent} isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  );
}

// Boîte à moustaches : boîte Q1–Q3, médiane, moustaches aux bornes IQR, valeurs hors bornes en orange.
export function BoxStrip({ stats }) {
  const colors = useColors();
  const { min, q1, median, q3, max, lower_fence: lo, upper_fence: hi, n_outliers: nOut } = stats || {};
  if ([min, q1, median, q3, max].some((v) => v === null || v === undefined) || max === min) return null;
  const W = 600;
  const pad = 16;
  const x = (v) => pad + ((v - min) / (max - min)) * (W - 2 * pad);
  const wl = Math.max(min, lo ?? min);
  const wh = Math.min(max, hi ?? max);
  return (
    <figure className="boxstrip">
      <svg viewBox="0 0 600 66" role="img" aria-label={`Minimum ${fmt(min)}, médiane ${fmt(median)}, maximum ${fmt(max)}`}>
        {min < wl && <line x1={x(min)} x2={x(wl)} y1="22" y2="22" stroke={colors.warm} strokeWidth="4" strokeLinecap="round" />}
        {max > wh && <line x1={x(wh)} x2={x(max)} y1="22" y2="22" stroke={colors.warm} strokeWidth="4" strokeLinecap="round" />}
        <line x1={x(wl)} x2={x(wh)} y1="22" y2="22" stroke={colors.text} strokeWidth="1.5" />
        <rect x={x(q1)} y="9" width={Math.max(x(q3) - x(q1), 2)} height="26" fill={colors.boxFill} stroke={colors.accent} strokeWidth="1.5" />
        <line x1={x(median)} x2={x(median)} y1="9" y2="35" stroke={colors.accent} strokeWidth="3" />
        <text x={x(min)} y="58" fontSize="11" fill={colors.text} textAnchor="start">{fmt(min)}</text>
        <text x={x(median)} y="58" fontSize="11" fill={colors.accent} textAnchor="middle">médiane {fmt(median)}</text>
        <text x={x(max)} y="58" fontSize="11" fill={colors.text} textAnchor="end">{fmt(max)}</text>
      </svg>
      <figcaption>{nOut ? `${fmt(nOut)} valeur(s) hors des bornes IQR (en orange).` : "Aucune valeur hors des bornes IQR."}</figcaption>
    </figure>
  );
}

// Barres horizontales : un pourcentage (ou un effectif) par variable.
export function RankChart({ data, valueKey, nameKey = "feature", unit = "%", color }) {
  const colors = useColors();
  const rows = data.filter((d) => d[valueKey] > 0).sort((a, b) => b[valueKey] - a[valueKey]).slice(0, 15);
  if (!rows.length) return <p className="muted">Aucune valeur à signaler.</p>;
  return (
    <ResponsiveContainer width="100%" height={Math.max(120, rows.length * 26 + 30)}>
      <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 16, bottom: 0, left: 8 }}>
        <CartesianGrid horizontal={false} stroke={colors.grid} />
        <XAxis type="number" tick={{ fontSize: 11, fill: colors.text }} />
        <YAxis type="category" dataKey={nameKey} tick={{ fontSize: 12, fill: colors.text }} width={130} tickFormatter={short} />
        <Tooltip formatter={(v) => [`${fmt(v)} ${unit}`, ""]} cursor={{ fill: colors.cursor }} />
        <Bar dataKey={valueKey} fill={color ?? colors.accent} isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  );
}

// Matrice de corrélation : teal = positive, orange = négative, intensité = |r|.
export function CorrHeatmap({ corr }) {
  const colors = useColors();
  const [hover, setHover] = useState(null);
  const { columns = [], matrix = [] } = corr || {};
  if (matrix.length < 2) return <p className="muted">Il faut au moins deux variables numériques.</p>;
  const bg = (r) => (r === null ? colors.unknown : r >= 0 ? `rgba(${colors.pos},${Math.min(r, 1)})` : `rgba(${colors.neg},${Math.min(-r, 1)})`);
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
                  style={{ background: bg(r), color: r !== null && Math.abs(r) > 0.5 ? colors.onHeat : "inherit" }}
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
      <div className="legend" aria-hidden="true"><span>−1</span><i className="legend-bar" /><span>+1</span></div>
    </div>
  );
}

// Nuage de points, coloré selon la cible si c'est une classification.
export function ScatterView({ data }) {
  const colors = useColors();
  if (!data) return null;
  if (!data.points.length) return <p className="muted">Pas de points communs à afficher.</p>;
  const groups = data.group_by ? [...new Set(data.points.map((p) => p.group))] : [null];
  const tick = { fontSize: 11, fill: colors.text };
  return (
    <ResponsiveContainer width="100%" height={320}>
      <ScatterChart margin={{ top: 10, right: 16, bottom: 20, left: 0 }}>
        <CartesianGrid stroke={colors.grid} />
        <XAxis type="number" dataKey="x" name={data.x} tick={tick} label={{ value: data.x, position: "bottom", fontSize: 12, fill: colors.text }} />
        <YAxis type="number" dataKey="y" name={data.y} tick={tick} width={60} />
        <Tooltip cursor={{ strokeDasharray: "3 3" }} />
        {data.group_by && <Legend verticalAlign="top" height={24} />}
        {groups.map((g, i) => (
          <Scatter
            key={String(g)}
            name={g === null ? "Observations" : `${data.group_by} = ${g}`}
            data={g === null ? data.points : data.points.filter((p) => p.group === g)}
            fill={colors.palette[i % colors.palette.length]}
            fillOpacity={0.6}
            isAnimationActive={false}
          />
        ))}
      </ScatterChart>
    </ResponsiveContainer>
  );
}