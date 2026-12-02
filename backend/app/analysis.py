"""Analyse automatique d'un dataset.

Ce module ne modifie jamais les données : il détecte le type de chaque variable,
calcule des statistiques, repère les anomalies et propose des traitements
accompagnés d'une justification statistique.
"""
from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np
import pandas as pd

TIME_PATTERN = r"^\d{1,2}:\d{2}(:\d{2})?$"
ID_NAME = re.compile(r"(^|[^a-z])(id|uuid|guid|idx|index)([^a-z]|$)", re.I)

# --------------------------------------------------------------------------- #
# Options proposées à l'utilisateur, par type de variable
# --------------------------------------------------------------------------- #
OPTIONS: dict[str, dict[str, list[str]]] = {
    "numeric": {
        "impute": ["none", "mean", "median", "most_frequent", "constant_0", "drop_rows"],
        "outliers": ["none", "clip_iqr", "clip_percentile"],
        "transform": ["none", "standard", "minmax", "robust", "power"],
        "normalize": [],
    },
    "categorical": {
        "impute": ["none", "most_frequent", "constant_unknown", "drop_rows"],
        "outliers": [],
        "transform": ["none", "onehot", "ordinal", "frequency"],
        "normalize": ["none", "strip", "strip_lower"],
    },
    "datetime": {
        "impute": ["none", "most_frequent", "drop_rows"],
        "outliers": [],
        "transform": ["none", "extract_components"],
        "normalize": [],
    },
    "time": {
        "impute": ["none", "most_frequent", "drop_rows"],
        "outliers": [],
        "transform": ["none", "extract_components"],
        "normalize": [],
    },
    "identifier": {"impute": [], "outliers": [], "transform": [], "normalize": []},
    "constant": {"impute": [], "outliers": [], "transform": [], "normalize": []},
}

LABELS: dict[str, dict[str, str]] = {
    "action": {"keep": "Conserver", "drop": "Supprimer la colonne"},
    "impute": {
        "none": "Aucune imputation",
        "mean": "Moyenne",
        "median": "Médiane",
        "most_frequent": "Valeur la plus fréquente",
        "constant_0": "Constante 0",
        "constant_unknown": "Catégorie « Inconnu »",
        "drop_rows": "Supprimer les lignes concernées",
    },
    "outliers": {
        "none": "Ne pas traiter",
        "clip_iqr": "Borner (règle IQR × 1,5)",
        "clip_percentile": "Borner (percentiles 1 % – 99 %)",
    },
    "transform": {
        "none": "Aucune transformation",
        "standard": "Standardisation (z-score)",
        "minmax": "Min-Max [0, 1]",
        "robust": "Échelle robuste (médiane / IQR)",
        "power": "Yeo-Johnson (réduit l'asymétrie)",
        "onehot": "One-hot encoding",
        "ordinal": "Encodage ordinal",
        "frequency": "Encodage par fréquence",
        "extract_components": "Extraire les composantes (date / heure)",
    },
    "normalize": {
        "none": "Aucun nettoyage du texte",
        "strip": "Supprimer les espaces superflus",
        "strip_lower": "Espaces + minuscules",
    },
}

KIND_LABELS = {
    "numeric": "Numérique",
    "categorical": "Catégorielle",
    "datetime": "Date",
    "time": "Heure",
    "identifier": "Identifiant",
    "constant": "Constante",
}


def clean(v: Any) -> Any:
    """Convertit récursivement en types JSON (NaN -> None, numpy -> python)."""
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(x) for x in v]
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, (float, np.floating)):
        return None if np.isinf(v) else float(v)
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    return v


# --------------------------------------------------------------------------- #
# Détection des types
# --------------------------------------------------------------------------- #
def parse_dates(s: pd.Series) -> pd.Series:
    """Convertit une colonne texte en dates (les valeurs invalides deviennent NaT)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    t = s.astype(str).where(s.notna())
    nn = t.dropna()
    dayfirst = bool(len(nn)) and bool(nn.str.contains(r"[/.]").mean() > 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(t, errors="coerce", dayfirst=dayfirst)


def detect_kind(s: pd.Series, name: str) -> str:
    """numeric | categorical | datetime | time | identifier | constant."""
    nn = s.dropna()
    n = len(nn)
    nu = nn.nunique()
    if nu <= 1:
        return "constant"
    if pd.api.types.is_bool_dtype(s):
        return "categorical"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    id_like_name = bool(ID_NAME.search(name)) or name.lower().startswith("unnamed")
    if pd.api.types.is_numeric_dtype(s):
        if id_like_name and nu / n > 0.5:
            return "identifier"
        if pd.api.types.is_integer_dtype(s) and nu == n and nu > 20 and nn.is_monotonic_increasing:
            return "identifier"
        return "numeric"
    txt = nn.astype(str).str.strip()
    if txt.str.match(TIME_PATTERN).mean() > 0.95:
        return "time"
    # un identifiant peut se répéter (un client a plusieurs transactions) : on regarde le nom et la forme des valeurs
    if nu / n > 0.5 and (id_like_name or txt.str.match(r"^[A-Za-z]{0,3}[-_]?\d+$").mean() > 0.9):
        return "identifier"
    if txt.str.contains(r"\d").mean() > 0.9 and txt.str.contains(r"[-/.]").mean() > 0.9:
        if parse_dates(txt).notna().mean() > 0.9:
            return "datetime"
    if nu / n > 0.95 and n > 20:
        return "identifier"  # texte libre / clé : quasiment une valeur par ligne
    return "categorical"


def infer_problem_type(y: pd.Series) -> str:
    """classification ou regression, d'après la cible."""
    nn = y.dropna()
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "classification"
    if nn.nunique() <= 20 and np.allclose(nn, np.round(nn)):
        return "classification"
    return "regression"


# --------------------------------------------------------------------------- #
# Statistiques
# --------------------------------------------------------------------------- #
def numeric_stats(s: pd.Series) -> dict[str, Any]:
    x = pd.to_numeric(s, errors="coerce").dropna().astype(float)
    if x.empty:
        return {}
    q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((x < lo) | (x > hi)).sum())
    return {
        "count": int(len(x)),
        "mean": x.mean(),
        "std": x.std() if len(x) > 1 else 0.0,
        "min": x.min(),
        "q1": q1,
        "median": med,
        "q3": q3,
        "max": x.max(),
        "skew": x.skew() if len(x) > 2 else 0.0,
        "iqr": iqr,
        "lower_fence": lo,
        "upper_fence": hi,
        "n_outliers": n_out,
        "pct_outliers": n_out / len(x) * 100,
        "n_zeros": int((x == 0).sum()),
        "n_negative": int((x < 0).sum()),
    }


def categorical_stats(s: pd.Series) -> dict[str, Any]:
    nn = s.dropna()
    vc = nn.astype(str).value_counts()
    n = len(nn)
    return {
        "count": int(n),
        "n_unique": int(vc.size),
        "top": vc.index[0] if n else None,
        "top_count": int(vc.iloc[0]) if n else 0,
        "top_pct": float(vc.iloc[0] / n * 100) if n else 0.0,
        "n_rare": int((vc / n < 0.01).sum()) if n else 0,
        "top_values": [{"value": k, "count": int(v)} for k, v in vc.head(15).items()],
    }


def datetime_stats(s: pd.Series, kind: str) -> dict[str, Any]:
    nn = s.dropna()
    if kind == "time":
        h = nn.astype(str).str.extract(r"^(\d{1,2}):")[0].astype(float)
        return {"count": int(len(nn)), "min_hour": h.min(), "max_hour": h.max(), "n_unique": int(nn.nunique())}
    d = parse_dates(nn)
    return {
        "count": int(len(nn)),
        "min": d.min(),
        "max": d.max(),
        "n_invalid": int(d.isna().sum()),
        "n_unique": int(nn.nunique()),
    }


def feature_stats(s: pd.Series, kind: str) -> dict[str, Any]:
    if kind in ("identifier", "constant"):
        # Pour un identifiant, « modalités rares » ou « valeur la plus fréquente » n'ont pas de sens : on résume l'essentiel.
        nn = s.dropna()
        return {"count": int(len(nn)), "n_unique": int(nn.nunique()), "examples": [str(v) for v in nn.drop_duplicates().head(3)]}
    if kind == "numeric":
        return numeric_stats(s)
    if kind in ("datetime", "time"):
        return datetime_stats(s, kind)
    return categorical_stats(s)


def distribution(s: pd.Series, kind: str, bins: int = 20, as_categories: bool = False) -> dict[str, Any]:
    """Données prêtes à tracer : histogramme (numérique) ou barres (autres).

    - identifiant / constante : rien à tracer (type « none ») ;
    - numérique entier avec peu de valeurs (ex. score de 1 à 10) ou cible de classification : une barre par valeur exacte.
    """
    if kind in ("identifier", "constant"):
        return {"type": "none", "items": []}
    if kind == "numeric":
        x = pd.to_numeric(s, errors="coerce").dropna().astype(float)
        if x.empty:
            return {"type": "numeric", "items": []}
        if as_categories or (x.nunique() <= 12 and np.allclose(x, np.round(x))):
            vc = x.value_counts().sort_index()
            return {"type": "categorical", "items": [{"label": f"{k:g}", "count": int(v)} for k, v in vc.items()]}
        counts, edges = np.histogram(x, bins=min(bins, max(int(x.nunique()), 1)))
        items = [
            {"label": f"{edges[i]:.3g} – {edges[i + 1]:.3g}", "count": int(c), "lo": float(edges[i]), "hi": float(edges[i + 1])}
            for i, c in enumerate(counts)
        ]
        return {"type": "numeric", "items": items}
    if kind in ("datetime", "time"):
        nn = s.dropna()
        if kind == "time":
            key = nn.astype(str).str.extract(r"^(\d{1,2}):")[0].astype(float).dropna().astype(int)
        else:
            key = parse_dates(nn).dt.to_period("M").dropna().astype(str)
        vc = key.value_counts().sort_index()
        return {"type": "categorical", "items": [{"label": str(k), "count": int(v)} for k, v in vc.items()]}
    vc = s.dropna().astype(str).value_counts().head(15)
    return {"type": "categorical", "items": [{"label": str(k), "count": int(v)} for k, v in vc.items()]}


# --------------------------------------------------------------------------- #
# Vue d'ensemble + EDA
# --------------------------------------------------------------------------- #
def kinds_of(df: pd.DataFrame) -> dict[str, str]:
    return {c: detect_kind(df[c], c) for c in df.columns}


def dataset_summary(df: pd.DataFrame, kinds: dict[str, str]) -> dict[str, Any]:
    id_cols = [c for c, k in kinds.items() if k == "identifier"]
    n_cells = df.shape[0] * df.shape[1]
    miss = int(df.isna().sum().sum())
    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "n_duplicates": int(df.duplicated().sum()),
        "n_duplicates_excl_ids": int(df.drop(columns=id_cols).duplicated().sum()) if id_cols and len(id_cols) < df.shape[1] else None,
        "n_missing_cells": miss,
        "pct_missing_cells": miss / n_cells * 100 if n_cells else 0.0,
        "n_rows_with_missing": int(df.isna().any(axis=1).sum()),
        "memory_kb": float(df.memory_usage(deep=True).sum() / 1024),
        "kind_counts": pd.Series(list(kinds.values())).value_counts().to_dict(),
    }


def correlations(df: pd.DataFrame, kinds: dict[str, str], target: str | None = None, max_cols: int = 30) -> dict[str, Any]:
    cols = [c for c, k in kinds.items() if k == "numeric"]
    if target and target in df.columns and target not in cols and pd.api.types.is_numeric_dtype(df[target]):
        cols.append(target)
    cols = cols[:max_cols]
    if len(cols) < 2:
        return {"columns": cols, "matrix": [], "high_pairs": []}
    corr = df[cols].apply(pd.to_numeric, errors="coerce").corr()
    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = corr.loc[a, b]
            if pd.notna(r) and abs(r) >= 0.9:
                pairs.append({"a": a, "b": b, "r": float(r)})
    return {"columns": cols, "matrix": corr.to_numpy(), "high_pairs": pairs}


def run_eda(df: pd.DataFrame, target: str | None = None) -> dict[str, Any]:
    kinds = kinds_of(df)
    feats, missing, outliers = [], [], []
    for c in df.columns:
        s, k = df[c], kinds[c]
        n_miss = int(s.isna().sum())
        st = feature_stats(s, k)
        feats.append({
            "name": c,
            "role": "target" if c == target else "feature",
            "kind": k,
            "dtype": str(s.dtype),
            "n_missing": n_miss,
            "pct_missing": n_miss / len(df) * 100 if len(df) else 0.0,
            "n_unique": int(s.nunique()),
            "stats": st,
            "distribution": distribution(s, k, as_categories=(c == target and infer_problem_type(s) == "classification")),
        })
        missing.append({"feature": c, "pct": n_miss / len(df) * 100 if len(df) else 0.0, "n": n_miss})
        if k == "numeric":
            outliers.append({"feature": c, "n": st.get("n_outliers", 0), "pct": st.get("pct_outliers", 0.0)})
    return clean({
        "summary": dataset_summary(df, kinds),
        "features": feats,
        "missing": missing,
        "outliers": outliers,
        "correlations": correlations(df, kinds, target),
        "labels": {"kinds": KIND_LABELS},
    })


# --------------------------------------------------------------------------- #
# Anomalies et recommandations
# --------------------------------------------------------------------------- #
def _a(kind: str, severity: str, detail: str) -> dict[str, str]:
    return {"type": kind, "severity": severity, "detail": detail}


def _fmt(x: float) -> str:
    return f"{x:,.4g}".replace(",", " ")


def recommend_feature(df: pd.DataFrame, name: str, kind: str) -> dict[str, Any]:
    s = df[name]
    n_rows = len(df)
    miss = int(s.isna().sum())
    miss_pct = miss / n_rows * 100 if n_rows else 0.0
    st = feature_stats(s, kind)
    anomalies: list[dict[str, str]] = []
    why: list[str] = []
    rec = {"action": "keep", "normalize": "none", "impute": "none", "outliers": "none", "transform": "none"}

    if kind == "constant":
        anomalies.append(_a("constant", "warning", "Une seule valeur (variance nulle)."))
        rec["action"] = "drop"
        why.append("Suppression : une variable constante n'apporte aucune information au modèle.")
    elif kind == "identifier":
        nu = int(s.nunique())
        anomalies.append(_a("identifier", "warning", f"{nu} valeurs distinctes sur {n_rows} lignes : ressemble à un identifiant."))
        rec["action"] = "drop"
        why.append("Suppression : un identifiant unique n'a pas de pouvoir de généralisation et favorise le sur-apprentissage.")
    else:
        if miss:
            sev = "critical" if miss_pct > 30 else "warning" if miss_pct >= 5 else "info"
            anomalies.append(_a("missing", sev, f"{miss} valeurs manquantes ({miss_pct:.1f} %)."))
        if miss_pct > 60:
            rec["action"] = "drop"
            why.append(f"Suppression : {miss_pct:.0f} % de valeurs manquantes, une imputation serait peu fiable.")

    if rec["action"] == "keep" and kind == "numeric":
        skew = st.get("skew") or 0.0
        n_out, pct_out = st.get("n_outliers", 0), st.get("pct_outliers", 0.0)
        if abs(skew) > 1:
            anomalies.append(_a("skew", "warning", f"Distribution très asymétrique (asymétrie = {skew:.2f})."))
        if n_out:
            anomalies.append(_a("outliers", "warning" if pct_out > 5 else "info",
                                f"{n_out} outlier(s) ({pct_out:.1f} %) hors de [{_fmt(st['lower_fence'])} ; {_fmt(st['upper_fence'])}]."))
        if st.get("n_negative"):
            anomalies.append(_a("negative", "info", f"{st['n_negative']} valeur(s) négative(s)."))
        if s.nunique() <= 10:
            anomalies.append(_a("discrete", "info", f"Variable discrète : seulement {s.nunique()} valeurs distinctes."))
        if miss:
            if abs(skew) < 0.5 and n_out == 0:
                rec["impute"] = "mean"
                why.append(f"Imputation par la moyenne : distribution quasi symétrique (asymétrie {skew:.2f}) et aucun outlier.")
            else:
                rec["impute"] = "median"
                why.append(f"Imputation par la médiane : asymétrie {skew:.2f} et {n_out} outlier(s) ; la médiane y est peu sensible.")
        if n_out and pct_out <= 10:
            rec["outliers"] = "clip_iqr"
            why.append(f"Bornage IQR : {n_out} valeurs rares ({pct_out:.1f} %) ; on les ramène aux bornes plutôt que de supprimer des lignes.")
        elif n_out:
            why.append(f"Outliers non traités : {pct_out:.0f} % des valeurs, probablement une distribution naturellement asymétrique.")
        if abs(skew) > 1:
            rec["transform"] = "power"
            why.append(f"Yeo-Johnson : asymétrie {skew:.2f} (> 1), la transformation rapproche la distribution d'une loi normale.")
        else:
            rec["transform"] = "standard"
            why.append(f"Standardisation : échelle [{_fmt(st['min'])} ; {_fmt(st['max'])}], écart-type {_fmt(st['std'])} ; "
                       "met la variable à une échelle comparable aux autres.")

    elif rec["action"] == "keep" and kind == "categorical":
        nn = s.dropna().astype(str)
        n_raw, n_strip, n_low = nn.nunique(), nn.str.strip().nunique(), nn.str.strip().str.lower().nunique()
        if n_low < n_raw:
            rec["normalize"] = "strip_lower" if n_low < n_strip else "strip"
            anomalies.append(_a("text_variants", "warning", f"{n_raw - n_low} variante(s) d'écriture (espaces ou casse) : {n_raw} → {n_low} modalités."))
            why.append(f"Nettoyage du texte : fusionne des variantes d'une même modalité ({n_raw} → {n_low}).")
        n_eff = n_low if n_low < n_raw else n_raw
        st_cat = categorical_stats(s)
        if st_cat["n_rare"] and n_eff > 5:
            anomalies.append(_a("rare", "info", f"{st_cat['n_rare']} modalité(s) rare(s) (< 1 % des lignes)."))
        if miss:
            if miss_pct <= 2:
                rec["impute"] = "most_frequent"
                why.append(f"Imputation par le mode : seulement {miss_pct:.1f} % de manquants, la distribution est peu déformée.")
            else:
                rec["impute"] = "constant_unknown"
                why.append(f"Catégorie « Inconnu » : {miss_pct:.1f} % de manquants ; le mode fausserait la distribution et l'absence peut être informative.")
        if n_eff == 2:
            rec["transform"] = "ordinal"
            why.append("Encodage ordinal (0/1) : variable binaire, une seule colonne suffit.")
        elif n_eff <= 15:
            rec["transform"] = "onehot"
            why.append(f"One-hot : {n_eff} modalités sans ordre naturel, pas d'ordre artificiel imposé.")
        else:
            rec["transform"] = "frequency"
            anomalies.append(_a("high_cardinality", "warning", f"Cardinalité élevée : {n_eff} modalités."))
            why.append(f"Encodage par fréquence : {n_eff} modalités, un one-hot créerait trop de colonnes.")

    elif rec["action"] == "keep" and kind in ("datetime", "time"):
        label = "heures" if kind == "time" else "dates"
        if kind == "time" or not pd.api.types.is_datetime64_any_dtype(s):
            anomalies.append(_a("text_type", "info", f"Les {label} sont stockées comme du texte."))
        if kind == "datetime":
            n_bad = st.get("n_invalid", 0)
            if n_bad:
                anomalies.append(_a("invalid_date", "warning", f"{n_bad} valeur(s) non reconnue(s) comme date."))
        rec["transform"] = "extract_components"
        why.append("Extraction des composantes : un modèle ne sait pas exploiter une date ou une heure sous forme de texte."
                   + (" L'heure est aussi encodée en sin/cos car 23 h et 0 h sont proches." if kind == "time" else ""))
        if miss:
            rec["impute"] = "drop_rows" if miss_pct < 2 else "none"
            why.append("Valeurs manquantes : lignes supprimées (< 2 %)." if miss_pct < 2 else "Valeurs manquantes : composantes imputées par la médiane.")

    return {
        "feature": name,
        "role": "feature",
        "kind": kind,
        "dtype": str(s.dtype),
        "n_missing": miss,
        "pct_missing": miss_pct,
        "n_unique": int(s.nunique()),
        "stats": st,
        "anomalies": anomalies,
        "recommendation": rec,
        "justification": why,
        "options": OPTIONS[kind],
    }


def recommend_target(df: pd.DataFrame, target: str) -> dict[str, Any]:
    s = df[target]
    miss = int(s.isna().sum())
    problem = infer_problem_type(s)
    kind = "numeric" if pd.api.types.is_numeric_dtype(s) else "categorical"
    anomalies, why = [], []
    if miss:
        anomalies.append(_a("missing", "critical", f"{miss} valeur(s) manquante(s) dans la cible."))
        why.append("Les lignes sans cible sont supprimées : on ne peut ni les apprendre ni les évaluer.")
    if problem == "classification":
        vc = s.dropna().value_counts(normalize=True)
        if len(vc) > 1 and vc.min() < 0.10:
            anomalies.append(_a("imbalance", "warning", f"Classes déséquilibrées : la classe minoritaire représente {vc.min() * 100:.1f} %."))
            why.append("Découpage train/test stratifié pour garder la même proportion de classes ; évaluer avec rappel / F1 plutôt qu'avec l'accuracy seule.")
        else:
            why.append("Découpage train/test stratifié sur la cible.")
    else:
        sk = numeric_stats(s).get("skew") or 0.0
        if abs(sk) > 1:
            anomalies.append(_a("skew", "info", f"Cible asymétrique (asymétrie = {sk:.2f}) : envisager une transformation log."))
        why.append("Cible continue : aucune transformation appliquée automatiquement.")
    why.append("La cible n'est jamais mise à l'échelle ni encodée par l'application.")
    return {
        "feature": target,
        "role": "target",
        "problem_type": problem,
        "kind": kind,
        "dtype": str(s.dtype),
        "n_missing": miss,
        "pct_missing": miss / len(df) * 100 if len(df) else 0.0,
        "n_unique": int(s.nunique()),
        "stats": feature_stats(s, kind),
        "anomalies": anomalies,
        "recommendation": {"action": "keep", "normalize": "none", "impute": "none", "outliers": "none", "transform": "none"},
        "justification": why,
        "options": {"impute": [], "outliers": [], "transform": [], "normalize": []},
    }


# --------------------------------------------------------------------------- #
# Fuite de cible et colonnes redondantes
# --------------------------------------------------------------------------- #
MAX_GROUPS = 20          # au-delà, « retrouver la cible » devient trivial (un groupe par ligne)


def _drop_choice() -> dict[str, str]:
    return {"action": "drop", "normalize": "none", "impute": "none", "outliers": "none", "transform": "none"}


def detect_target_leakage(df: pd.DataFrame, kinds: dict[str, str], target: str) -> dict[str, str]:
    """Variables qui permettent, à elles seules, de retrouver (presque) parfaitement la cible.

    Classification : on prédit la cible par la classe majoritaire de chaque valeur de la variable. Si l'erreur est
    <= 1 % ET au moins 5 fois plus faible que celle du « toujours la classe majoritaire », la variable est suspecte
    (exemple : `alive` = « yes » / « no » pour la cible `survived`).
    Régression : corrélation |r| >= 0,99 (variable numérique) ou rapport de corrélation >= 0,99 (variable catégorielle).
    """
    y = df[target]
    problem = infer_problem_type(y)
    n = int(y.notna().sum())
    out: dict[str, str] = {}
    for c in df.columns:
        if c == target or kinds[c] in ("identifier", "constant", "datetime", "time"):
            continue
        s = df[c]
        d = pd.DataFrame({"f": s, "y": y}).dropna()
        if len(d) < 20 or d["f"].nunique() < 2:
            continue
        nu = d["f"].nunique()
        if problem == "classification":
            if nu > MAX_GROUPS or nu > len(d) / 10:
                continue
            best = pd.crosstab(d["f"], d["y"]).max(axis=1).sum()
            base = d["y"].value_counts().iloc[0]
            err, base_err = 1 - best / len(d), 1 - base / len(d)
            if base_err > 0 and err <= 0.01 and err <= 0.2 * base_err:
                out[c] = (f"« {c} » permet à elle seule de retrouver la cible « {target} » dans {100 * (1 - err):.1f} % des cas "
                          f"(en prédisant toujours la classe majoritaire : {100 * (1 - base_err):.1f} %).")
        else:
            if kinds[c] == "numeric" and pd.api.types.is_numeric_dtype(s):
                r = pd.to_numeric(d["f"], errors="coerce").corr(pd.to_numeric(d["y"], errors="coerce"))
                if pd.notna(r) and abs(r) >= 0.99:
                    out[c] = f"« {c} » est presque une copie de la cible « {target} » (corrélation r = {r:.3f})."
            elif nu <= MAX_GROUPS and nu <= len(d) / 10:
                yy = pd.to_numeric(d["y"], errors="coerce")
                total = ((yy - yy.mean()) ** 2).sum()
                between = yy.groupby(d["f"]).apply(lambda g: len(g) * (g.mean() - yy.mean()) ** 2).sum()
                if total > 0 and between / total >= 0.99:
                    out[c] = f"« {c} » détermine presque exactement la cible « {target} » (rapport de corrélation = {between / total:.3f})."
    return out


def detect_redundancy(df: pd.DataFrame, kinds: dict[str, str], exclude: set[str]) -> tuple[dict[str, tuple[str, str]], dict[str, list[str]]]:
    """Colonnes redondantes entre elles (variables catégorielles ou numériques à peu de valeurs).

    - copie 1:1 (« class » et « pclass ») : une des deux est à supprimer ; on garde la numérique, sinon la première ;
    - dépendance fonctionnelle (« who » détermine « adult_male ») : simple information, aucune suppression forcée.
    Retourne (colonnes à supprimer -> (colonne gardée, raison), notes d'information par colonne).
    """
    n = len(df)
    cols = [c for c in df.columns if c not in exclude and kinds[c] in ("categorical", "numeric")
            and 2 <= df[c].nunique() <= 50 and df[c].nunique() <= max(n / 5, 2)][:40]
    drops: dict[str, tuple[str, str]] = {}
    notes: dict[str, list[str]] = {}
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if a in drops or b in drops:
                continue
            d = df[[a, b]].dropna()
            if len(d) < 20:
                continue
            na, nb, npair = d[a].nunique(), d[b].nunique(), len(d.drop_duplicates())
            if na < 2 or nb < 2:
                continue
            if npair == na == nb:
                drop, keep = (a, b) if (kinds[a] == "categorical" and kinds[b] == "numeric") else (b, a)
                drops[drop] = (keep, f"« {drop} » est une copie de « {keep} » : chaque valeur de l'une correspond à une seule valeur de l'autre.")
            elif npair == na and na > nb:
                notes.setdefault(b, []).append(f"Entièrement déterminée par « {a} » ({na} valeurs → {nb} valeurs) : information redondante.")
            elif npair == nb and nb > na:
                notes.setdefault(a, []).append(f"Entièrement déterminée par « {b} » ({nb} valeurs → {na} valeurs) : information redondante.")
    return drops, notes


def _force_drop(entry: dict[str, Any], anomaly: dict[str, str], reason: str) -> None:
    entry["anomalies"].insert(0, anomaly)
    entry["recommendation"] = _drop_choice()
    entry["justification"] = [reason]


def run_recommendations(df: pd.DataFrame, target: str | None = None) -> dict[str, Any]:
    kinds = kinds_of(df)
    feats = []
    for c in df.columns:
        feats.append(recommend_target(df, c) if c == target else recommend_feature(df, c, kinds[c]))
    summary = dataset_summary(df, kinds)
    global_anoms = []

    leaks = detect_target_leakage(df, kinds, target) if target else {}
    redundant, dep_notes = detect_redundancy(df, kinds, exclude=({target} if target else set()) | set(leaks))
    for entry in feats:
        name = entry["feature"]
        if entry["role"] != "feature":
            continue
        if name in leaks:
            _force_drop(entry, _a("target_leakage", "critical", "Fuite de cible probable : " + leaks[name]),
                        "Suppression : cette variable permet de retrouver la cible. Un modèle apprendrait la réponse au lieu de la prédire. "
                        "Si elle n'est pas connue au moment de la prédiction, elle ne doit pas être utilisée.")
            global_anoms.append(_a("target_leakage", "critical", "Fuite de cible probable : " + leaks[name]))
        elif name in redundant:
            keep, reason = redundant[name]
            _force_drop(entry, _a("redundant", "warning", "Colonne redondante : " + reason),
                        f"Suppression : « {name} » n'apporte aucune information de plus que « {keep} » ; la garder double le poids de cette information.")
            global_anoms.append(_a("redundant", "warning", "Colonne redondante : " + reason))
        for note in dep_notes.get(name, []):
            entry["anomalies"].append(_a("dependency", "info", note))
    if summary["n_duplicates"]:
        global_anoms.append(_a("duplicates", "warning", f"{summary['n_duplicates']} ligne(s) entièrement dupliquée(s)."))
    for p in correlations(df, kinds, target)["high_pairs"]:
        global_anoms.append(_a("correlation", "info", f"{p['a']} et {p['b']} très corrélées (r = {p['r']:.2f}) : redondance possible."))
    return clean({
        "summary": summary,
        "features": feats,
        "dataset_anomalies": global_anoms,
        "recommend_remove_duplicates": bool(summary["n_duplicates"]),
        "labels": {**LABELS, "kinds": KIND_LABELS},
    })