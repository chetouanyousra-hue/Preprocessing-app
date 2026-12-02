// Icônes de la barre latérale (tracé simple, couleur héritée du texte).
const base = {
  width: 24, height: 24, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor",
  strokeWidth: 1.8, strokeLinecap: "round", strokeLinejoin: "round", "aria-hidden": "true", focusable: "false",
};

export const IconUpload = () => (
  <svg {...base}><path d="M12 16V5m0 0L8 9m4-4l4 4" /><path d="M4 16v2.5A1.5 1.5 0 005.5 20h13a1.5 1.5 0 001.5-1.5V16" /></svg>
);
export const IconChart = () => (
  <svg {...base}><path d="M4 20h16" /><path d="M7 20v-7M12 20V5M17 20v-10" /></svg>
);
export const IconSliders = () => (
  <svg {...base}><path d="M4 7h9M17 7h3M4 17h3M11 17h9" /><circle cx="15" cy="7" r="2" /><circle cx="9" cy="17" r="2" /></svg>
);
export const IconDownload = () => (
  <svg {...base}><path d="M12 4v11m0 0l-4-4m4 4l4-4" /><path d="M4 17v1.5A1.5 1.5 0 005.5 20h13a1.5 1.5 0 001.5-1.5V17" /></svg>
);
export const IconMoon = () => (
  <svg {...base}><path d="M20 14.2A8 8 0 019.8 4 8 8 0 1020 14.2z" /></svg>
);
export const IconSun = () => (
  <svg {...base}><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" /></svg>
);
export const IconCheck = () => (
  <svg {...base}><path d="M5 12.5l4.5 4.5L19 7.5" /></svg>
);