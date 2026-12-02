"""API FastAPI de l'application de Data Preprocessing & Cleaning.

Lancer :  uvicorn app.main:app --reload --port 8000
Docs interactives : http://localhost:8000/docs
"""
from __future__ import annotations

import io
import uuid
from typing import Any, Literal, Union

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .analysis import clean, correlations, infer_problem_type, kinds_of, run_eda, run_recommendations
from .report import build_report
from .transform import Config, normalize_choice, preview_feature, run_pipeline

MAX_BYTES = 50 * 1024 * 1024

app = FastAPI(title="Data Preprocessing & Cleaning", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Stockage en mémoire (un dataset = une entrée). Suffisant pour un TP ; à remplacer par une base/disque en production.
STORE: dict[str, dict[str, Any]] = {}


# --------------------------------------------------------------------------- #
# Modèles de requête
# --------------------------------------------------------------------------- #
class ConfigIn(BaseModel):
    learning_type: Literal["supervised", "unsupervised"] = "supervised"
    target: str | None = None
    test_size: float = Field(0.2, ge=0.05, le=0.5)
    random_state: int = Field(42, ge=0, le=2**32 - 1)      # graine : même graine = même découpage et mêmes lignes SMOTE


class ChoiceIn(BaseModel):
    action: Literal["keep", "drop"] = "keep"
    normalize: str = "none"
    impute: str = "none"
    outliers: str = "none"
    transform: str = "none"


class PreviewIn(BaseModel):
    feature: str
    choice: ChoiceIn


class ResamplingIn(BaseModel):
    method: Literal["none", "smote"] = "none"
    sampling: Union[Literal["auto"], float] = "auto"        # « auto » = parité ; un nombre = ratio minoritaire / majoritaire (2 classes)
    k_neighbors: int = Field(5, ge=1, le=50)


class ApplyIn(BaseModel):
    choices: dict[str, ChoiceIn] = {}
    remove_duplicates: bool = False
    resampling: ResamplingIn = ResamplingIn()


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #
def read_table(filename: str, content: bytes) -> pd.DataFrame:
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if ext in ("xlsx", "xlsm"):
        df = pd.read_excel(io.BytesIO(content))
    elif ext in ("csv", "txt", "tsv"):
        df = None
        for enc in ("utf-8-sig", "latin-1"):
            try:
                df = pd.read_csv(io.BytesIO(content), sep=None, engine="python", encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if df is None:
            raise ValueError("Encodage du fichier non reconnu.")
    else:
        raise ValueError("Format non supporté : utilisez un fichier .csv ou .xlsx.")
    if df.shape[0] == 0 or df.shape[1] == 0:
        raise ValueError("Le fichier est vide.")
    cols, seen = [], {}
    for c in df.columns:
        base = str(c).strip() or "colonne"
        seen[base] = seen.get(base, 0) + 1
        cols.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
    df.columns = cols
    return df


def get_entry(dataset_id: str) -> dict[str, Any]:
    entry = STORE.get(dataset_id)
    if entry is None:
        raise HTTPException(404, "Dataset introuvable : importez-le de nouveau.")
    return entry


def get_config(entry: dict[str, Any]) -> Config:
    if entry["config"] is None:
        raise HTTPException(400, "Configurez d'abord le dataset (type d'apprentissage et cible).")
    return entry["config"]


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/datasets")
async def upload(file: UploadFile = File(...)) -> dict[str, Any]:
    content = await file.read()
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "Fichier trop volumineux (maximum 50 Mo).")
    try:
        df = read_table(file.filename or "", content)
    except Exception as e:  # noqa: BLE001 - message renvoyé tel quel à l'utilisateur
        raise HTTPException(422, f"Lecture impossible : {e}") from e
    dataset_id = uuid.uuid4().hex[:12]
    STORE[dataset_id] = {"df": df, "filename": file.filename, "config": None, "kinds": kinds_of(df), "result": None}
    return clean({
        "dataset_id": dataset_id,
        "filename": file.filename,
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "columns": [{"name": c, "dtype": str(df[c].dtype), "kind": STORE[dataset_id]["kinds"][c]} for c in df.columns],
        "preview": df.head(10).to_dict("records"),
    })


@app.put("/api/datasets/{dataset_id}/config")
def set_config(dataset_id: str, body: ConfigIn) -> dict[str, Any]:
    entry = get_entry(dataset_id)
    df = entry["df"]
    problem = None
    if body.learning_type == "supervised":
        if not body.target or body.target not in df.columns:
            raise HTTPException(422, "Choisissez une variable cible présente dans le dataset.")
        if df[body.target].notna().sum() == 0:
            raise HTTPException(422, "La variable cible ne contient aucune valeur.")
        problem = infer_problem_type(df[body.target])
    entry["config"] = Config(
        learning_type=body.learning_type,
        target=body.target if body.learning_type == "supervised" else None,
        test_size=body.test_size,
        random_state=body.random_state,
    )
    entry["result"] = None
    return {"ok": True, "problem_type": problem}


@app.get("/api/datasets/{dataset_id}/eda")
def eda(dataset_id: str) -> dict[str, Any]:
    entry = get_entry(dataset_id)
    cfg = entry["config"]
    return run_eda(entry["df"], cfg.target if cfg else None)


@app.get("/api/datasets/{dataset_id}/scatter")
def scatter(dataset_id: str, x: str, y: str, max_points: int = 800) -> dict[str, Any]:
    entry = get_entry(dataset_id)
    df = entry["df"]
    if x not in df.columns or y not in df.columns:
        raise HTTPException(422, "Colonne inconnue.")
    cfg = entry["config"]
    sub = pd.DataFrame({"x": pd.to_numeric(df[x], errors="coerce"), "y": pd.to_numeric(df[y], errors="coerce")})
    group = None
    if cfg and cfg.supervised and infer_problem_type(df[cfg.target]) == "classification" and df[cfg.target].nunique() <= 10:
        sub["group"] = df[cfg.target].astype(str)
        group = cfg.target
    sub = sub.dropna(subset=["x", "y"])
    if len(sub) > max_points:
        sub = sub.sample(max_points, random_state=0)
    return clean({"x": x, "y": y, "group_by": group, "points": sub.to_dict("records")})


@app.get("/api/datasets/{dataset_id}/recommendations")
def recommendations(dataset_id: str) -> dict[str, Any]:
    entry = get_entry(dataset_id)
    cfg = get_config(entry)
    return run_recommendations(entry["df"], cfg.target if cfg.supervised else None)


@app.post("/api/datasets/{dataset_id}/preview")
def preview(dataset_id: str, body: PreviewIn) -> dict[str, Any]:
    entry = get_entry(dataset_id)
    cfg = get_config(entry)
    if body.feature not in entry["df"].columns or (cfg.supervised and body.feature == cfg.target):
        raise HTTPException(422, "Variable inconnue ou variable cible (non transformable).")
    try:
        return preview_feature(entry["df"], cfg, entry["kinds"], body.feature, body.choice.model_dump())
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/api/datasets/{dataset_id}/apply")
def apply(dataset_id: str, body: ApplyIn) -> dict[str, Any]:
    entry = get_entry(dataset_id)
    cfg = get_config(entry)
    cfg.remove_duplicates = body.remove_duplicates
    df = entry["df"]
    try:
         result = run_pipeline(df, cfg, entry["kinds"], {k: v.model_dump() for k, v in body.choices.items()},
                              resampling=body.resampling.model_dump())
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    entry["result"] = result
    train, test = result["train"], result["test"]
    return clean({
        "summary": result["summary"],
        "applied": result["applied"],
        "columns": list(train.columns),
        "preview_train": train.head(8).to_dict("records"),
        "has_test": test is not None,
    })


def _csv(df: pd.DataFrame, name: str) -> Response:
    return Response(df.to_csv(index=False).encode("utf-8-sig"), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


def get_result(entry: dict[str, Any]) -> dict[str, Any]:
    if entry["result"] is None:
        raise HTTPException(409, "Appliquez d'abord les transformations (onglet Export).")
    return entry["result"]


@app.get("/api/datasets/{dataset_id}/download/dataset")
def download_dataset(dataset_id: str, part: Literal["train", "test", "all"] = "train") -> Response:
    entry = get_entry(dataset_id)
    result = get_result(entry)
    stem = (entry["filename"] or "dataset").rsplit(".", 1)[0]
    train, test = result["train"], result["test"]
    if part == "test":
        if test is None:
            raise HTTPException(404, "Pas de jeu de test (apprentissage non supervisé).")
        return _csv(test, f"{stem}_test_transforme.csv")
    if part == "all" and test is not None:
        both = pd.concat([train.assign(split="train"), test.assign(split="test")], ignore_index=True)
        return _csv(both, f"{stem}_transforme_complet.csv")
    return _csv(train, f"{stem}_{'train_' if test is not None else ''}transforme.csv")


@app.get("/api/datasets/{dataset_id}/download/report")
def download_report(dataset_id: str) -> Response:
    entry = get_entry(dataset_id)
    result = get_result(entry)
    cfg = result["config"]
    df = entry["df"]
    recs = run_recommendations(df, cfg.target if cfg.supervised else None)
    corr = correlations(df, entry["kinds"], cfg.target)
    corr_df = pd.DataFrame(corr["matrix"], index=corr["columns"], columns=corr["columns"]).round(4) if len(corr["matrix"]) else None
    problem = infer_problem_type(df[cfg.target]) if cfg.supervised else None
    data = build_report(entry["filename"] or "dataset", len(df), recs, result, problem, corr_df)
    stem = (entry["filename"] or "dataset").rsplit(".", 1)[0]
    return Response(data, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f'attachment; filename="rapport_{stem}.xlsx"'})


@app.get("/api/datasets/{dataset_id}/download/pipeline")
def download_pipeline(dataset_id: str) -> Response:
    """Préprocesseur ajusté sur le train (joblib) : à réutiliser sur de nouvelles données."""
    entry = get_entry(dataset_id)
    result = get_result(entry)
    buf = io.BytesIO()
    joblib.dump({"plans": result["plans"], "config": result["config"], "columns": list(result["train"].columns)}, buf)
    return Response(buf.getvalue(), media_type="application/octet-stream",
                    headers={"Content-Disposition": 'attachment; filename="preprocesseur.joblib"'})
