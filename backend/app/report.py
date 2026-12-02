"""Rapport Excel : une ligne par feature (statistiques, anomalies, recommandation, traitement réellement appliqué)."""
from __future__ import annotations

import io
from datetime import datetime
from typing import Any

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .analysis import KIND_LABELS, LABELS

FIELD_ORDER = ("normalize", "impute", "outliers", "transform")


def _role(r: dict[str, Any], app: dict[str, Any]) -> str:
    """Rôle affiché : une colonne supprimée n'est plus une « variable explicative »."""
    if r["role"] == "target":
        return "Cible"
    if app["choice"].get("action") == "drop":
        return {"identifier": "Identifiant (exclu)", "constant": "Constante (exclue)"}.get(r["kind"], "Variable explicative (supprimée)")
    return "Variable explicative"


def describe_choice(choice: dict[str, str]) -> str:
    if choice.get("action") == "drop":
        return "Supprimer la colonne"
    parts = [LABELS[f][choice[f]] for f in FIELD_ORDER if choice.get(f, "none") != "none"]
    return " + ".join(parts) if parts else "Aucun traitement"


def _learned(d: dict[str, Any]) -> str:
    def f(v):
        return f"{v:.6g}" if isinstance(v, float) else str(v)
    return "; ".join(f"{k} = {f(v)}" for k, v in d.items())

def _resampling_text(info: dict[str, Any]) -> str:
    if info.get("method") != "smote":
        return "Aucun"
    sampling = "parité (auto)" if info["sampling"] == "auto" else f"ratio minoritaire / majoritaire = {info['sampling']:g}"
    return (f"SMOTE : {info['n_synthetic']} ligne(s) synthétique(s) ajoutée(s) au train ({info['n_before']} → {info['n_after']} lignes) ; "
            f"{sampling} ; k_neighbors = {info['k_neighbors']} ; random_state = {info['random_state']}")

def _fmt_stat(v):
    return round(v, 4) if isinstance(v, float) else v


def build_report(filename: str, n_rows: int, recs: dict[str, Any], result: dict[str, Any], problem_type: str | None,
                 corr: pd.DataFrame | None = None) -> bytes:
    cfg, summary, applied = result["config"], result["summary"], result["applied"]

    rows = []
    for r in recs["features"]:
        name, st = r["feature"], r["stats"]
        app = applied[name]
        same = app["choice"] == r["recommendation"] if r["role"] == "feature" else None
        rows.append({
            "Feature": name,
            "Rôle": _role(r, app),
            "Type détecté": KIND_LABELS.get(r["kind"], r["kind"]),
            "Type pandas": r["dtype"],
            "Valeurs renseignées": n_rows - r["n_missing"],
            "Manquants (n)": r["n_missing"],
            "Manquants (%)": round(r["pct_missing"], 2),
            "Valeurs distinctes": r["n_unique"],
            "Moyenne": _fmt_stat(st.get("mean")),
            "Écart-type": _fmt_stat(st.get("std")),
            "Min": _fmt_stat(st.get("min")),
            "Q1": _fmt_stat(st.get("q1")),
            "Médiane": _fmt_stat(st.get("median")),
            "Q3": _fmt_stat(st.get("q3")),
            "Max": _fmt_stat(st.get("max")),
            "Asymétrie": _fmt_stat(st.get("skew")),
            "Outliers (n)": st.get("n_outliers"),
            "Outliers (%)": _fmt_stat(st.get("pct_outliers")),
            "Modalité dominante": f"{st['top']} ({st['top_pct']:.1f} %)" if st.get("top") is not None else None,
            "Anomalies détectées": "\n".join(f"[{a['severity']}] {a['detail']}" for a in r["anomalies"]) or "Aucune",
            "Recommandation": describe_choice(r["recommendation"]),
            "Justification statistique": "\n".join(r["justification"]),
            "Choix de l'utilisateur": describe_choice(app["choice"]) if r["role"] == "feature" else "—",
            "Conforme à la recommandation": None if same is None else ("Oui" if same else "Non"),
            "Transformation réellement appliquée": app["applied"],
            "Paramètres appris (sur le train)": _learned(app["learned"]),
            "Colonnes produites": ", ".join(app["output_columns"]) or "—",
        })
    features_df = pd.DataFrame(rows)

    ro = summary["row_operations"]
    summary_rows = [
        ("Fichier", filename),
        ("Date de génération", datetime.now().strftime("%d/%m/%Y %H:%M")),
        ("Type d'apprentissage", "Supervisé" if cfg.supervised else "Non supervisé"),
        ("Variable cible", cfg.target if cfg.supervised else "—"),
        ("Type de problème", {"classification": "Classification", "regression": "Régression"}.get(problem_type or "", "—")),
        ("Lignes en entrée", summary["n_rows_input"]),
        ("Doublons supprimés", ro["duplicates_removed"] if cfg.remove_duplicates else "Non demandé"),
        ("Lignes sans cible supprimées", ro["rows_dropped_missing_target"]),
        ("Lignes supprimées par variable", _learned(ro["rows_dropped_by_feature"]) or "Aucune"),
        ("Dimensions du train (lignes, colonnes)", " × ".join(map(str, summary["train_shape"]))),
        ("Dimensions du test (lignes, colonnes)", " × ".join(map(str, summary["test_shape"])) if summary["test_shape"] else "Pas de test"),
        ("Découpage stratifié", "Oui" if summary["stratified"] else "Non"),
        ("Taille du test", f"{cfg.test_size:.0%}" if cfg.supervised else "—"),
        ("Graine aléatoire (random_state)", cfg.random_state),
        ("Prévention du data leakage", summary["leakage_note"]),
        ("Rééchantillonnage du train", _resampling_text(summary["resampling"])),
        ("Répartition des classes du train : avant", _learned(summary["resampling"].get("classes_before", {})) or "—"),
        ("Répartition des classes du train : après", _learned(summary["resampling"].get("classes_after", {})) or "—"),
        ("Valeurs manquantes restantes", summary["nan_remaining"]),
        ("Avertissements", " | ".join(summary["warnings"]) or "Aucun"),
    ]
    summary_df = pd.DataFrame(summary_rows, columns=["Élément", "Valeur"])

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        summary_df.to_excel(xw, sheet_name="Résumé", index=False)
        features_df.to_excel(xw, sheet_name="Rapport par feature", index=False)
        if corr is not None:
            corr.to_excel(xw, sheet_name="Corrélations")
        for ws in xw.book.worksheets:
            _style(ws, wrap_cols=("Valeur", "Anomalies détectées", "Justification statistique", "Transformation réellement appliquée",
                                  "Paramètres appris (sur le train)", "Colonnes produites"))
        xw.book["Rapport par feature"].freeze_panes = "B2"
    return buf.getvalue()


WRAP_WIDTHS = {
    "Valeur": 80,
    "Anomalies détectées": 60,
    "Justification statistique": 80,
    "Transformation réellement appliquée": 55,
    "Paramètres appris (sur le train)": 55,
    "Colonnes produites": 50,
}
LINE_HEIGHT = 13.5
MAX_ROW_HEIGHT = 160


def _lines(text: Any, width: float) -> int:
    """Nombre de lignes occupées par un texte dans une colonne de cette largeur."""
    if text is None:
        return 1
    chars = max(int(width * 1.05), 8)
    return sum(max(1, -(-len(part) // chars)) for part in str(text).split("\n"))


def _style(ws, wrap_cols: tuple[str, ...]) -> None:
    head_fill = PatternFill("solid", fgColor="15424A")
    headers = [c.value for c in ws[1]]
    widths: dict[int, float] = {}
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = head_fill
        c.alignment = Alignment(vertical="center", wrap_text=True)
    for i, h in enumerate(headers, start=1):
        letter = get_column_letter(i)
        longest = max((len(str(c.value)) for c in ws[letter][1:] if c.value is not None), default=10)
        wrap = h in wrap_cols
        width = WRAP_WIDTHS.get(h, 40) if wrap else min(max(12, len(str(h or "")) + 2, min(longest + 2, 28)), 28)
        ws.column_dimensions[letter].width = width
        widths[i] = width
        for c in ws[letter][1:]:
            c.alignment = Alignment(wrap_text=wrap, vertical="top")
    ws.row_dimensions[1].height = 32
    for row in ws.iter_rows(min_row=2):
        n = max((_lines(c.value, widths[c.column]) for c in row if c.alignment.wrap_text), default=1)
        ws.row_dimensions[row[0].row].height = min(max(15, n * LINE_HEIGHT + 3), MAX_ROW_HEIGHT)
    ws.auto_filter.ref = ws.dimensions