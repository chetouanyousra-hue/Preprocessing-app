"""Application des transformations choisies par l'utilisateur.

Règle centrale anti-fuite de données (data leakage) :
    1. on sépare train / test AVANT toute statistique apprise ;
    2. chaque transformateur (médiane, bornes IQR, moyenne/écart-type, catégories...)
       est ajusté (`fit`) sur le TRAIN uniquement ;
    3. le test reçoit seulement `transform` avec les paramètres appris sur le train.
Seules les opérations « sans état » (suppression de doublons, de lignes sans cible,
extraction du jour/mois/heure d'une date) sont faites avant la séparation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)

from .analysis import (
    OPTIONS,
    categorical_stats,
    clean,
    distribution,
    infer_problem_type,
    numeric_stats,
    parse_dates,
)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    learning_type: str = "supervised"      # supervised | unsupervised
    target: str | None = None
    test_size: float = 0.2
    random_state: int = 42
    remove_duplicates: bool = False

    @property
    def supervised(self) -> bool:
        return self.learning_type == "supervised" and bool(self.target)


DEFAULT_CHOICE = {"action": "keep", "normalize": "none", "impute": "none", "outliers": "none", "transform": "none"}


def normalize_choice(kind: str, choice: dict[str, Any] | None) -> dict[str, str]:
    """Complète et valide le choix de l'utilisateur pour une variable."""
    c = dict(DEFAULT_CHOICE)
    c.update({k: v for k, v in (choice or {}).items() if k in c})
    if c["action"] not in ("keep", "drop"):
        raise ValueError(f"Action invalide : {c['action']}")
    if c["action"] == "keep":
        for field in ("impute", "outliers", "transform", "normalize"):
            if c[field] != "none" and c[field] not in OPTIONS[kind][field]:
                raise ValueError(f"Option « {c[field]} » invalide pour « {field} » (variable de type {kind}).")
    return c


# --------------------------------------------------------------------------- #
# Transformateurs sur mesure (compatibles scikit-learn)
# --------------------------------------------------------------------------- #
class IQRClipper(BaseEstimator, TransformerMixin):
    """Borne les valeurs à [Q1 - k·IQR ; Q3 + k·IQR] calculés sur le train."""

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X, y=None):
        x = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(x, [25, 75])
        iqr = q3 - q1
        self.lower_, self.upper_ = q1 - self.factor * iqr, q3 + self.factor * iqr
        self.n_clipped_ = int(np.sum((x < self.lower_) | (x > self.upper_)))
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Borne les valeurs aux percentiles [low ; high] calculés sur le train."""

    def __init__(self, low: float = 1, high: float = 99):
        self.low = low
        self.high = high

    def fit(self, X, y=None):
        x = np.asarray(X, dtype=float)
        self.lower_, self.upper_ = np.nanpercentile(x, [self.low, self.high])
        self.n_clipped_ = int(np.sum((x < self.lower_) | (x > self.upper_)))
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Remplace chaque modalité par sa fréquence dans le train (inconnue -> 0)."""

    def fit(self, X, y=None):
        s = pd.Series(np.asarray(X, dtype=object).ravel())
        self.freq_ = s.value_counts(normalize=True).to_dict()
        return self

    def transform(self, X):
        s = pd.Series(np.asarray(X, dtype=object).ravel())
        return s.map(self.freq_).fillna(0.0).to_numpy(dtype=float).reshape(-1, 1)


class DateTimeFeatures(BaseEstimator, TransformerMixin):
    """Extrait des composantes d'une date ou d'une heure.

    Au `fit`, on retient uniquement les composantes non constantes du train
    (ex. `year` est ignoré si toutes les dates sont de la même année).
    """

    def __init__(self, kind: str = "datetime"):
        self.kind = kind

    def _components(self, X) -> dict[str, np.ndarray]:
        s = pd.Series(np.asarray(X, dtype=object).ravel())
        if self.kind == "time":
            h = pd.to_numeric(s.astype(str).str.extract(r"^(\d{1,2}):")[0], errors="coerce").to_numpy(dtype=float)
            ang = 2 * np.pi * h / 24
            return {"hour": h, "hour_sin": np.sin(ang), "hour_cos": np.cos(ang)}
        d = parse_dates(s)
        comps = {
            "year": d.dt.year,
            "month": d.dt.month,
            "day": d.dt.day,
            "dayofweek": d.dt.dayofweek,
        }
        if (d.dt.hour.fillna(0) != 0).any() or (d.dt.minute.fillna(0) != 0).any():
            comps["hour"] = d.dt.hour
        return {k: pd.to_numeric(v, errors="coerce").to_numpy(dtype=float) for k, v in comps.items()}

    def fit(self, X, y=None):
        comps = self._components(X)
        self.keep_ = [k for k, v in comps.items() if len(np.unique(v[~np.isnan(v)])) > 1]
        self.ignored_ = [k for k in comps if k not in self.keep_]
        return self

    def transform(self, X):
        comps = self._components(X)
        n = len(next(iter(comps.values())))
        cols = [comps.get(k, np.full(n, np.nan)) for k in self.keep_]
        return np.column_stack(cols) if cols else np.empty((n, 0))


# --------------------------------------------------------------------------- #
# Plan de transformation d'une variable
# --------------------------------------------------------------------------- #
class FeaturePlan:
    """Enchaînement d'étapes (nettoyage -> imputation -> outliers -> encodage/échelle) pour UNE colonne."""

    def __init__(self, name: str, kind: str, choice: dict[str, str]):
        self.name, self.kind, self.choice = name, kind, choice
        self.steps: list[dict[str, Any]] = []
        self.output_columns: list[str] = [name]
        self.raw_passthrough = False

    # -- valeurs d'entrée sous forme de tableau 2D ---------------------------
    def _values(self, df: pd.DataFrame) -> np.ndarray:
        s = df[self.name]
        if self.kind == "numeric":
            return pd.to_numeric(s, errors="coerce").to_numpy(dtype=float).reshape(-1, 1)
        mask = s.isna().to_numpy()
        t = s.astype(str)
        norm = self.choice["normalize"]
        if norm in ("strip", "strip_lower"):
            t = t.str.replace(r"\s+", " ", regex=True).str.strip()
        if norm == "strip_lower":
            t = t.str.lower()
        arr = t.to_numpy(dtype=object).copy()
        arr[mask] = np.nan
        return arr.reshape(-1, 1)

    def _add(self, label: str, est, X, learned: dict[str, Any] | None = None):
        X = est.fit_transform(X)
        self.steps.append({"label": label, "est": est, "learned": learned or {}})
        return X

    # -- apprentissage (train uniquement) ------------------------------------
    def fit(self, train: pd.DataFrame) -> "FeaturePlan":
        c, k = self.choice, self.kind
        passthrough = all(c[f] == "none" for f in ("outliers", "transform", "normalize")) and c["impute"] in ("none", "drop_rows")
        if passthrough or k in ("identifier", "constant"):
            self.raw_passthrough = True
            if c["impute"] == "drop_rows":
                self.steps.append({"label": "Suppression des lignes avec valeur manquante (avant découpage)", "est": None, "learned": {}})
            return self
        X = self._values(train)

        # 1) imputation
        imp = c["impute"]
        if imp in ("mean", "median", "most_frequent"):
            est = SimpleImputer(strategy=imp, keep_empty_features=True)
            X = self._add(f"Imputation ({ {'mean': 'moyenne', 'median': 'médiane', 'most_frequent': 'valeur la plus fréquente'}[imp] })", est, X)
            self.steps[-1]["learned"] = {"valeur_imputation": est.statistics_[0]}
        elif imp == "constant_0":
            X = self._add("Imputation (constante 0)", SimpleImputer(strategy="constant", fill_value=0), X, {"valeur_imputation": 0})
        elif imp == "constant_unknown":
            X = self._add("Imputation (« Inconnu »)", SimpleImputer(strategy="constant", fill_value="Inconnu"), X, {"valeur_imputation": "Inconnu"})
        elif imp == "drop_rows":
            self.steps.append({"label": "Suppression des lignes avec valeur manquante (avant découpage)", "est": None, "learned": {}})

        # 2) outliers (numérique)
        out = c["outliers"]
        if out == "clip_iqr":
            est = IQRClipper(1.5)
            X = self._add("Bornage IQR × 1,5", est, X)
            self.steps[-1]["learned"] = {"borne_basse": est.lower_, "borne_haute": est.upper_, "n_valeurs_bornees_train": est.n_clipped_}
        elif out == "clip_percentile":
            est = PercentileClipper(1, 99)
            X = self._add("Bornage percentiles 1 %-99 %", est, X)
            self.steps[-1]["learned"] = {"borne_basse": est.lower_, "borne_haute": est.upper_, "n_valeurs_bornees_train": est.n_clipped_}

        # 3) transformation / encodage
        tr = c["transform"]
        if tr == "standard":
            est = StandardScaler()
            X = self._add("Standardisation (z-score)", est, X)
            self.steps[-1]["learned"] = {"moyenne": est.mean_[0], "ecart_type": est.scale_[0]}
        elif tr == "minmax":
            est = MinMaxScaler()
            X = self._add("Min-Max [0, 1]", est, X)
            self.steps[-1]["learned"] = {"min": est.data_min_[0], "max": est.data_max_[0]}
        elif tr == "robust":
            est = RobustScaler()
            X = self._add("Échelle robuste (médiane / IQR)", est, X)
            self.steps[-1]["learned"] = {"mediane": est.center_[0], "iqr": est.scale_[0]}
        elif tr == "power":
            est = PowerTransformer(method="yeo-johnson", standardize=True)
            X = self._add("Yeo-Johnson + standardisation", est, X)
            self.steps[-1]["learned"] = {"lambda": est.lambdas_[0]}
        elif tr == "onehot":
            est = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            X = self._add("One-hot encoding", est, X)
            self.output_columns = [str(n) for n in est.get_feature_names_out([self.name])]
            self.steps[-1]["learned"] = {"n_modalites": len(est.categories_[0])}
        elif tr == "ordinal":
            est = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
            X = self._add("Encodage ordinal", est, X)
            self.steps[-1]["learned"] = {"modalites": [str(m) for m in est.categories_[0]]}
        elif tr == "frequency":
            est = FrequencyEncoder()
            X = self._add("Encodage par fréquence", est, X)
            self.steps[-1]["learned"] = {"n_modalites": len(est.freq_)}
        elif tr == "extract_components":
            est = DateTimeFeatures(kind=k)
            X = self._add("Extraction des composantes", est, X)
            self.output_columns = [f"{self.name}_{n}" for n in est.keep_]
            self.steps[-1]["learned"] = {"composantes": est.keep_, "composantes_constantes_ignorees": est.ignored_}
            if X.shape[1] > 0:
                imp2 = SimpleImputer(strategy="median", keep_empty_features=True)
                self._add("Imputation des composantes (médiane)", imp2, X, {"valeurs": imp2.fit(X).statistics_})
        return self

    # -- application (train ou test) -----------------------------------------
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.raw_passthrough:
            return df[[self.name]].copy()
        X = self._values(df)
        for step in self.steps:
            if step["est"] is not None:
                X = step["est"].transform(X)
        return pd.DataFrame(X, columns=self.output_columns, index=df.index)

    def describe(self) -> str:
        labels = []
        if self.choice["normalize"] != "none":
            labels.append("Nettoyage du texte (" + ("espaces" if self.choice["normalize"] == "strip" else "espaces + minuscules") + ")")
        labels += [s["label"] for s in self.steps]
        return " → ".join(labels) if labels else "Aucun traitement (colonne conservée telle quelle)"

    def learned(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for s in self.steps:
            out.update(s["learned"])
        return clean(out)


# --------------------------------------------------------------------------- #
# Lignes + découpage train / test
# --------------------------------------------------------------------------- #
def prepare_rows(df: pd.DataFrame, cfg: Config, choices: dict[str, dict[str, str]]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Opérations sans état faites AVANT le découpage (aucune statistique apprise)."""
    w = df.copy()
    log: dict[str, Any] = {"duplicates_removed": 0, "rows_dropped_missing_target": 0, "rows_dropped_by_feature": {}}
    if cfg.remove_duplicates:
        n = len(w)
        w = w.drop_duplicates()
        log["duplicates_removed"] = n - len(w)
    if cfg.supervised:
        n = len(w)
        w = w[w[cfg.target].notna()]
        log["rows_dropped_missing_target"] = n - len(w)
    for feat, ch in choices.items():
        if feat in w.columns and ch.get("action") == "keep" and ch.get("impute") == "drop_rows":
            n = len(w)
            w = w[w[feat].notna()]
            log["rows_dropped_by_feature"][feat] = n - len(w)
    return w.reset_index(drop=True), log


def split_rows(w: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame | None, bool]:
    """Supervisé : train/test (stratifié si classification). Non supervisé : pas de découpage."""
    if not cfg.supervised:
        return w, None, False
    y = w[cfg.target]
    strat = y if infer_problem_type(y) == "classification" and y.value_counts().min() >= 2 else None
    try:
        train, test = train_test_split(w, test_size=cfg.test_size, random_state=cfg.random_state, stratify=strat)
        stratified = strat is not None
    except ValueError:
        train, test = train_test_split(w, test_size=cfg.test_size, random_state=cfg.random_state)
        stratified = False
    return train.reset_index(drop=True), test.reset_index(drop=True), stratified


# --------------------------------------------------------------------------- #
# Exécution complète
# --------------------------------------------------------------------------- #
def run_pipeline(df: pd.DataFrame, cfg: Config, kinds: dict[str, str], choices: dict[str, dict[str, Any]]) -> dict[str, Any]:
    norm = {c: normalize_choice(kinds[c], choices.get(c)) for c in df.columns if not (cfg.supervised and c == cfg.target)}
    w, rowlog = prepare_rows(df, cfg, norm)
    train, test, stratified = split_rows(w, cfg)

    plans: dict[str, FeaturePlan] = {}
    applied: dict[str, dict[str, Any]] = {}
    parts_train, parts_test = [], []
    for col, ch in norm.items():
        if ch["action"] == "drop":
            applied[col] = {"kind": kinds[col], "choice": ch, "applied": "Colonne supprimée", "output_columns": [], "learned": {}}
            continue
        plan = FeaturePlan(col, kinds[col], ch).fit(train)          # <- fit sur le TRAIN uniquement
        plans[col] = plan
        parts_train.append(plan.transform(train))
        if test is not None:
            parts_test.append(plan.transform(test))                  # <- transform seul sur le TEST
        applied[col] = {
            "kind": kinds[col],
            "choice": ch,
            "applied": plan.describe(),
            "output_columns": list(parts_train[-1].columns),
            "learned": plan.learned(),
            "rows_dropped": rowlog["rows_dropped_by_feature"].get(col, 0),
        }
    if cfg.supervised:
        parts_train.append(train[[cfg.target]])
        if test is not None:
            parts_test.append(test[[cfg.target]])
        applied[cfg.target] = {"kind": "target", "choice": dict(DEFAULT_CHOICE), "applied": "Cible conservée telle quelle (non transformée)",
                               "output_columns": [cfg.target], "learned": {}}
    train_out = pd.concat(parts_train, axis=1) if parts_train else pd.DataFrame(index=train.index)
    test_out = (pd.concat(parts_test, axis=1) if parts_test else pd.DataFrame(index=test.index)) if test is not None else None

    nan_left = int(train_out.isna().sum().sum()) + (int(test_out.isna().sum().sum()) if test_out is not None else 0)
    non_numeric = [c for c in train_out.columns if not pd.api.types.is_numeric_dtype(train_out[c]) and c != cfg.target]
    warnings = []
    if nan_left:
        warnings.append(f"{nan_left} valeur(s) manquante(s) subsistent : la plupart des modèles scikit-learn refuseront ces données.")
    if non_numeric:
        warnings.append("Colonnes non numériques conservées : " + ", ".join(non_numeric) + " (à encoder avant modélisation).")

    summary = {
        "n_rows_input": int(len(df)),
        "n_rows_after_row_ops": int(len(w)),
        "row_operations": rowlog,
        "train_shape": list(train_out.shape),
        "test_shape": list(test_out.shape) if test_out is not None else None,
        "stratified": stratified,
        "split": "supervised" if cfg.supervised else "none",
        "leakage_note": (
            "Découpage train/test effectué avant tout calcul ; tous les paramètres (médiane, moyenne, bornes IQR, catégories, échelles) "
            "sont appris sur le train uniquement puis appliqués au test."
            if cfg.supervised else
            "Apprentissage non supervisé : pas de partition ; les transformateurs sont ajustés sur l'ensemble du dataset."
        ),
        "nan_remaining": nan_left,
        "non_numeric_columns": non_numeric,
        "warnings": warnings,
    }
    return {"train": train_out, "test": test_out, "plans": plans, "applied": applied, "summary": summary, "config": cfg}


# --------------------------------------------------------------------------- #
# Aperçu avant / après pour une variable
# --------------------------------------------------------------------------- #
def _describe(s: pd.Series, kind: str | None = None) -> dict[str, Any]:
    kind = kind or ("numeric" if pd.api.types.is_numeric_dtype(s) else "categorical")
    st = numeric_stats(s) if kind == "numeric" else categorical_stats(s)
    return clean({
        "kind": kind,
        "n_missing": int(s.isna().sum()),
        "n_unique": int(s.nunique()),
        "stats": st,
        "distribution": distribution(s, kind),
    })


def preview_feature(df: pd.DataFrame, cfg: Config, kinds: dict[str, str], feature: str, choice: dict[str, Any]) -> dict[str, Any]:
    kind = kinds[feature]
    ch = normalize_choice(kind, choice)
    if ch["action"] == "drop":
        return {"dropped": True, "message": "Cette colonne sera supprimée du dataset transformé."}
    w, rowlog = prepare_rows(df, cfg, {feature: ch})
    train, _, _ = split_rows(w, cfg)
    plan = FeaturePlan(feature, kind, ch).fit(train)
    after = plan.transform(train)
    shown = list(after.columns)[:6]
    return clean({
        "dropped": False,
        "description": plan.describe(),
        "learned": plan.learned(),
        "rows_removed": int(len(df) - len(w)) if ch["impute"] == "drop_rows" else 0,
        "fit_on": f"{len(train)} lignes du train" if cfg.supervised else f"{len(train)} lignes (pas de découpage)",
        "before": _describe(train[feature], kind),
        "after": {c: _describe(after[c]) for c in shown},
        "output_columns": list(after.columns),
        "n_output_columns": int(after.shape[1]),
    })
