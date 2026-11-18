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


def describe_choice(choice: dict[str, str]) -> str:
    if choice.get("action") == "drop":
        return "Supprimer la colonne"
    parts = [LABELS[f][choice[f]] for f in FIELD_ORDER if choice.get(f, "none") != "none"]
    return " + ".join(parts) if parts else "Aucun traitement"


def _learned(d: dict[str, Any]) -> str:
    def f(v):
        return f"{v:.6g}" if isinstance(v, float) else str(v)
    return "; ".join(f"{k} = {f(v)}" for k, v in d.items())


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
            "Rôle": "Cible" if r["role"] == "target" else "Variable explicative",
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


def _style(ws, wrap_cols: tuple[str, ...]) -> None:
    head_fill = PatternFill("solid", fgColor="15424A")
    headers = [c.value for c in ws[1]]
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = head_fill
        c.alignment = Alignment(vertical="center", wrap_text=True)
    for i, h in enumerate(headers, start=1):
        letter = get_column_letter(i)
        longest = max((len(str(c.value)) for c in ws[letter] if c.value is not None), default=10)
        wide = h in wrap_cols
        ws.column_dimensions[letter].width = min(max(12, longest + 2), 70 if wide else 28)
        if wide:
            for c in ws[letter][1:]:
                c.alignment = Alignment(wrap_text=True, vertical="top")
    for row in ws.iter_rows(min_row=2):
        for c in row:
            if c.alignment is None or not c.alignment.wrap_text:
                c.alignment = Alignment(vertical="top")
    ws.auto_filter.ref = ws.dimensions
