import { APP_NAME, APP_TAGLINE } from "../brand.js";

// Logo : un tableau de données (3 lignes) validé par une coche. Les couleurs sont réglables (variables CSS acceptées).
export function LogoMark({ size = 40, bg = "#0A6B73", fg = "#FFFFFF", badge = "#F2A93B", check = "#FFFFFF" }) {
  return (
    <svg width={size} height={size} viewBox="0 0 48 48" role="img" aria-label={`Logo ${APP_NAME.join("")}`}>
      <rect width="48" height="48" rx="11" style={{ fill: bg }} />
      <rect x="9" y="11" width="30" height="6" rx="3" style={{ fill: fg }} />
      <rect x="9" y="21" width="18" height="6" rx="3" style={{ fill: fg, opacity: 0.75 }} />
      <rect x="9" y="31" width="14" height="6" rx="3" style={{ fill: fg, opacity: 0.5 }} />
      <circle cx="36" cy="34" r="8.5" style={{ fill: badge }} />
      <path d="M32 34.2l3 3 5.2-6" fill="none" stroke={check} strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

// Bloc de marque en haut de la barre latérale : fond de la couleur principale, logo + nom bien lisibles.
export function Brand() {
  return (
    <div className="brand">
      <LogoMark size={46} bg="var(--on-accent)" fg="var(--accent)" />
      <div className="brand-text">
        <span className="brand-name">{APP_NAME[0]}<b>{APP_NAME[1]}</b></span>
        <span className="brand-tag">{APP_TAGLINE}</span>
      </div>
    </div>
  );
}