"""Tests de bout en bout de l'API (upload -> config -> EDA -> recommandations -> apply -> exports)."""
import io

import openpyxl
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.demo_data import generate_fraude, generate_immobilier
from app.main import app

client = TestClient(app)


def upload(df: pd.DataFrame, name="data.csv"):
    buf = io.BytesIO()
    if name.endswith(".xlsx"):
        df.to_excel(buf, index=False)
        mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    else:
        buf.write(df.to_csv(index=False).encode("utf-8"))
        mime = "text/csv"
    r = client.post("/api/datasets", files={"file": (name, buf.getvalue(), mime)})
    assert r.status_code == 200, r.text
    return r.json()


def full_flow(df, name, config):
    info = upload(df, name)
    did = info["dataset_id"]
    assert client.put(f"/api/datasets/{did}/config", json=config).status_code == 200
    eda = client.get(f"/api/datasets/{did}/eda").json()
    recs = client.get(f"/api/datasets/{did}/recommendations").json()
    choices = {r["feature"]: r["recommendation"] for r in recs["features"] if r["role"] == "feature"}
    res = client.post(f"/api/datasets/{did}/apply", json={"choices": choices, "remove_duplicates": True})
    assert res.status_code == 200, res.text
    return did, info, eda, recs, res.json()


def test_fraude_end_to_end():
    did, info, eda, recs, res = full_flow(generate_fraude(), "fraude.csv", {"learning_type": "supervised", "target": "is_fraud"})
    assert info["n_rows"] == 1000 and info["n_cols"] == 14
    assert eda["summary"]["n_missing_cells"] > 0
    assert any(f["name"] == "montant" and f["kind"] == "numeric" for f in eda["features"])
    target = next(f for f in recs["features"] if f["role"] == "target")
    assert target["problem_type"] == "classification"
    assert any(a["type"] == "imbalance" for a in target["anomalies"])
    assert res["summary"]["nan_remaining"] == 0 and res["summary"]["stratified"] is True

    tr = pd.read_csv(io.BytesIO(client.get(f"/api/datasets/{did}/download/dataset?part=train").content))
    te = pd.read_csv(io.BytesIO(client.get(f"/api/datasets/{did}/download/dataset?part=test").content))
    allp = pd.read_csv(io.BytesIO(client.get(f"/api/datasets/{did}/download/dataset?part=all").content))
    assert len(tr) == 800 and len(te) == 200 and len(allp) == 1000 and "split" in allp.columns

    rep = client.get(f"/api/datasets/{did}/download/report")
    assert rep.status_code == 200
    wb = openpyxl.load_workbook(io.BytesIO(rep.content))
    assert {"Résumé", "Rapport par feature", "Corrélations"} <= set(wb.sheetnames)
    ws = wb["Rapport par feature"]
    headers = [c.value for c in ws[1]]
    assert "Transformation réellement appliquée" in headers and "Justification statistique" in headers
    assert ws.max_row == 15   # en-tête + 14 features
    assert client.get(f"/api/datasets/{did}/download/pipeline").status_code == 200


def test_second_dataset_excel_regression():
    did, info, eda, recs, res = full_flow(generate_immobilier(), "immobilier.xlsx", {"learning_type": "supervised", "target": "prix"})
    target = next(f for f in recs["features"] if f["role"] == "target")
    assert target["problem_type"] == "regression"
    kinds = {f["feature"]: f["kind"] for f in recs["features"]}
    assert kinds["pays"] == "constant" and kinds["id_annonce"] == "identifier" and kinds["date_annonce"] == "datetime"
    assert any(a["type"] == "duplicates" for a in recs["dataset_anomalies"])
    assert res["summary"]["nan_remaining"] == 0


def test_unsupervised_flow():
    did, *_ , res = full_flow(generate_immobilier(), "immo.csv", {"learning_type": "unsupervised"})
    assert res["has_test"] is False and res["summary"]["test_shape"] is None
    assert client.get(f"/api/datasets/{did}/download/dataset?part=test").status_code == 404


def test_preview_endpoint():
    info = upload(generate_fraude())
    did = info["dataset_id"]
    client.put(f"/api/datasets/{did}/config", json={"learning_type": "supervised", "target": "is_fraud"})
    r = client.post(f"/api/datasets/{did}/preview", json={"feature": "montant", "choice": {"impute": "median", "transform": "standard"}})
    assert r.status_code == 200
    assert r.json()["after"]["montant"]["n_missing"] == 0
    r = client.post(f"/api/datasets/{did}/preview", json={"feature": "lieu", "choice": {"transform": "standard"}})
    assert r.status_code == 422                       # standardisation invalide pour une catégorielle


def test_errors():
    assert client.get("/api/datasets/inconnu/eda").status_code == 404
    info = upload(generate_fraude())
    did = info["dataset_id"]
    assert client.get(f"/api/datasets/{did}/recommendations").status_code == 400                 # pas de config
    assert client.put(f"/api/datasets/{did}/config", json={"learning_type": "supervised", "target": "nope"}).status_code == 422
    assert client.get(f"/api/datasets/{did}/download/report").status_code == 409                 # rien d'appliqué
    bad = client.post("/api/datasets", files={"file": ("x.pdf", b"abc", "application/pdf")})
    assert bad.status_code == 422
