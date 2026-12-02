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
# Rééchantillonnage (SMOTE) : uniquement sur le TRAIN, après les transformations
# --------------------------------------------------------------------------- #
INTEGER_SUFFIXES = ("_year", "_month", "_day", "_dayofweek", "_hour")   # composantes de dates entières (pas hour_sin / hour_cos)


def _counts(y: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in y.value_counts().sort_index().items()}


def apply_resampling(train_out: pd.DataFrame, cfg: Config, applied: dict[str, dict[str, Any]],
                     resampling: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any], list[str]]:
    """SMOTE : crée des exemples synthétiques de la classe minoritaire à partir de ses voisins les plus proches.

    Règles de sécurité :
    - jamais sur le test (seul le train est modifié) ;
    - classification supervisée uniquement ; aucune valeur manquante, que des colonnes numériques ;
    - `k_neighbors` est réduit automatiquement si la classe minoritaire est trop petite ;
    - les lignes synthétiques sont « réparées » : une seule modalité à 1 par groupe one-hot, codes ordinaux et composantes
      de dates arrondis, pour éviter des valeurs impossibles (ex. 0,4 de « Visa » et 0,6 de « Cash »).
    """
    method = resampling.get("method", "none")
    if method == "none":
        return train_out, {"method": "none"}, []
    if method != "smote":
        raise ValueError(f"Méthode de rééchantillonnage inconnue : {method}")
    if not cfg.supervised:
        raise ValueError("SMOTE nécessite une variable cible (apprentissage supervisé).")
    y = train_out[cfg.target]
    if infer_problem_type(y) != "classification":
        raise ValueError("SMOTE est réservé aux problèmes de classification (la cible choisie est continue).")
    X = train_out.drop(columns=[cfg.target])
    if X.shape[1] == 0:
        raise ValueError("SMOTE impossible : il ne reste aucune variable explicative.")
    n_nan = int(X.isna().sum().sum())
    if n_nan:
        raise ValueError(f"SMOTE impossible : {n_nan} valeur(s) manquante(s) subsistent. Choisissez une imputation pour les variables concernées.")
    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        raise ValueError("SMOTE impossible : colonnes non numériques (" + ", ".join(non_numeric[:6]) + "). Encodez-les (one-hot, ordinal...) ou supprimez-les.")

    counts = y.value_counts()
    if len(counts) < 2:
        raise ValueError("SMOTE impossible : la cible ne contient qu'une seule classe.")
    n_min, n_max = int(counts.min()), int(counts.max())
    if n_min < 2:
        raise ValueError(f"SMOTE impossible : la classe minoritaire n'a que {n_min} exemple(s) dans le train (minimum 2).")

    warnings: list[str] = []
    k_asked = int(resampling.get("k_neighbors", 5))
    k = max(1, min(k_asked, n_min - 1))
    if k != k_asked:
        warnings.append(f"k_neighbors réduit de {k_asked} à {k} : la classe minoritaire n'a que {n_min} exemples dans le train.")

    sampling = resampling.get("sampling", "auto")
    if sampling == "auto":
        strategy: Any = "auto"
        target_ratio = None
    else:
        ratio = float(sampling)
        if len(counts) > 2:
            raise ValueError("Un ratio chiffré n'est possible qu'avec 2 classes : choisissez « auto » (parité) pour une cible multiclasse.")
        if not 0 < ratio <= 1:
            raise ValueError("Le ratio doit être compris entre 0 et 1 (classe minoritaire / classe majoritaire).")
        current = n_min / n_max
        if ratio <= current + 1e-9:
            raise ValueError(f"Le ratio demandé ({ratio:g}) est déjà atteint (ratio actuel : {current:.3f}) : SMOTE n'ajoute que des lignes.")
        strategy, target_ratio = ratio, ratio

    try:
        from imblearn.over_sampling import SMOTE
    except ImportError as e:
        raise ValueError("La bibliothèque imbalanced-learn est absente : python -m pip install imbalanced-learn") from e

    std = X.std(ddof=0)
    std = std[std > 0]
    if len(std) > 1 and std.max() / std.min() > 10:
        warnings.append(f"Échelles très différentes entre colonnes (écart-type de {std.min():.2g} à {std.max():.2g}) : SMOTE utilise des distances, "
                        "les colonnes à grande échelle dominent le choix des voisins. Standardisez les variables numériques.")

    sampler = SMOTE(sampling_strategy=strategy, k_neighbors=k, random_state=cfg.random_state)
    Xr, yr = sampler.fit_resample(X, y)
    Xr = pd.DataFrame(np.asarray(Xr, dtype=float), columns=X.columns)
    n_orig = len(X)
    syn = Xr.index[n_orig:]                                   # SMOTE ajoute les lignes synthétiques APRÈS les originales

    # réparation des colonnes « discrètes » sur les lignes synthétiques uniquement
    for feat, a in applied.items():
        cols = [c for c in a.get("output_columns", []) if c in Xr.columns]
        transform = a.get("choice", {}).get("transform")
        if not cols or a.get("kind") == "target":
            continue
        if transform == "onehot" and len(cols) > 1:
            block = Xr.loc[syn, cols].to_numpy()
            fixed = np.zeros_like(block)
            fixed[np.arange(len(block)), block.argmax(axis=1)] = 1.0
            Xr.loc[syn, cols] = fixed
        elif transform == "ordinal":
            Xr.loc[syn, cols] = Xr.loc[syn, cols].round()
        elif transform == "extract_components":
            for c in cols:
                if c.endswith(INTEGER_SUFFIXES):
                    Xr[c] = Xr[c].astype(float)
                    Xr.loc[syn, c] = Xr.loc[syn, c].round()

    out = Xr.copy()
    out[cfg.target] = pd.Series(yr).reset_index(drop=True).to_numpy()
    info = {
        "method": "smote",
        "k_neighbors": k,
        "sampling": "auto" if target_ratio is None else target_ratio,
        "random_state": cfg.random_state,
        "n_before": int(n_orig),
        "n_after": int(len(out)),
        "n_synthetic": int(len(out) - n_orig),
        "classes_before": _counts(y),
        "classes_after": _counts(out[cfg.target]),
    }
    return out, info, warnings
# --------------------------------------------------------------------------- #
# Exécution complète
# --------------------------------------------------------------------------- #
def run_pipeline(df: pd.DataFrame, cfg: Config, kinds: dict[str, str], choices: dict[str, dict[str, Any]],
                 resampling: dict[str, Any] | None = None) -> dict[str, Any]:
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

    n_train_before = int(len(train_out))
    resampling_info: dict[str, Any] = {"method": "none"}
    extra_warnings: list[str] = []
    if resampling and resampling.get("method", "none") != "none":
        train_out, resampling_info, extra_warnings = apply_resampling(train_out, cfg, applied, resampling)

    nan_left = int(train_out.isna().sum().sum()) + (int(test_out.isna().sum().sum()) if test_out is not None else 0)
    non_numeric = [c for c in train_out.columns if not pd.api.types.is_numeric_dtype(train_out[c]) and c != cfg.target]
    warnings = list(extra_warnings)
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
        "n_train_before_resampling": n_train_before,
        "resampling": resampling_info,
        "split": "supervised" if cfg.supervised else "none",
        "leakage_note": (
            "Découpage train/test effectué avant tout calcul ; tous les paramètres (médiane, moyenne, bornes IQR, catégories, échelles) "
            "sont appris sur le train uniquement puis appliqués au test."
            + (" Le rééchantillonnage (SMOTE) n'est appliqué qu'au train : le test garde sa distribution réelle." if resampling_info["method"] == "smote" else "")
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
