"""random_state et SMOTE : équilibrage du train uniquement, reproductibilité, garde-fous."""
import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from app.analysis import kinds_of, run_recommendations
from app.demo_data import generate_fraude, generate_immobilier
from app.main import app
from app.transform import Config, run_pipeline

client = TestClient(app)
SMOTE = {"method": "smote", "sampling": "auto", "k_neighbors": 5}


def choices_for(df, target):
    recs = run_recommendations(df, target)
    return {f["feature"]: dict(f["recommendation"]) for f in recs["features"] if f["role"] == "feature"}


def run(df, target="is_fraud", seed=42, resampling=None, choices=None):
    cfg = Config(target=target, random_state=seed)
    return run_pipeline(df, cfg, kinds_of(df), choices or choices_for(df, target), resampling=resampling)


def test_smote_balances_train_only():
    df = generate_fraude()
    base, res = run(df), run(df, resampling=SMOTE)
    t = res["train"]["is_fraud"].value_counts()
    assert t[0] == t[1] == base["train"]["is_fraud"].value_counts()[0]                 # parité
    assert res["summary"]["resampling"]["n_synthetic"] == t[1] - base["train"]["is_fraud"].value_counts()[1]
    pd.testing.assert_frame_equal(res["test"], base["test"])                           # le test n'est PAS touché
    assert res["summary"]["n_train_before_resampling"] == 800
    assert res["summary"]["train_shape"][0] == len(res["train"]) > 800
    assert res["summary"]["nan_remaining"] == 0
    assert "SMOTE" in res["summary"]["leakage_note"]


def test_original_rows_kept_and_synthetic_rows_valid():
    df = generate_fraude()
    base, res = run(df), run(df, resampling=SMOTE)
    n = len(base["train"])
    pd.testing.assert_frame_equal(res["train"].iloc[:n].reset_index(drop=True), base["train"].reset_index(drop=True))   # originaux inchangés
    syn = res["train"].iloc[n:]
    assert (syn["is_fraud"] == 1).all()                                                # on ne synthétise que la classe minoritaire
    for prefix in ("devise_", "lieu_", "canal_", "moyen_paiement_", "type_transaction_"):
        cols = [c for c in syn.columns if c.startswith(prefix)]
        assert (syn[cols].sum(axis=1) == 1).all() and set(np.unique(syn[cols])) <= {0.0, 1.0}   # une seule modalité par groupe one-hot
    for c in ("date_month", "date_day", "date_dayofweek", "heure_hour"):
        assert (syn[c] == syn[c].round()).all()                                        # composantes de dates entières


def test_random_state_reproducible_and_effective():
    df = generate_fraude()
    a, b = run(df, seed=7, resampling=SMOTE), run(df, seed=7, resampling=SMOTE)
    pd.testing.assert_frame_equal(a["train"], b["train"])
    pd.testing.assert_frame_equal(a["test"], b["test"])
    c = run(df, seed=8, resampling=SMOTE)
    assert not a["test"].equals(c["test"])                                             # autre graine = autre découpage
    assert a["summary"]["resampling"]["random_state"] == 7
    assert not a["train"].iloc[800:].equals(c["train"].iloc[800:])                     # autres lignes synthétiques


def test_ratio_for_binary_target():
    res = run(generate_fraude(), resampling={"method": "smote", "sampling": 0.5, "k_neighbors": 5})
    counts = res["train"]["is_fraud"].value_counts()
    assert abs(counts[1] / counts[0] - 0.5) < 0.01
    assert res["summary"]["resampling"]["sampling"] == 0.5


def test_k_is_reduced_when_minority_is_tiny():
    df = generate_fraude()
    df.loc[df.index[df["is_fraud"] == 1][4:], "is_fraud"] = 0                          # il ne reste que 4 fraudes
    res = run(df, resampling={"method": "smote", "sampling": "auto", "k_neighbors": 5})
    assert res["summary"]["resampling"]["k_neighbors"] <= 2
    assert any("k_neighbors réduit" in w for w in res["summary"]["warnings"])


def test_guards():
    df = generate_fraude()
    with pytest.raises(ValueError, match="manquante"):                                 # imputation désactivée -> NaN restants
        run(df, resampling=SMOTE, choices={"montant": {"transform": "standard"}, "devise": {"transform": "onehot"}})
    text_kept = choices_for(df, "is_fraud")
    text_kept["lieu"] = {"action": "keep", "impute": "constant_unknown", "transform": "none"}   # « lieu » reste du texte
    with pytest.raises(ValueError, match="non numériques"):
        run(df, resampling=SMOTE, choices=text_kept)
    with pytest.raises(ValueError, match="déjà atteint"):
        run(df, resampling={"method": "smote", "sampling": 0.01, "k_neighbors": 5})
    with pytest.raises(ValueError, match="entre 0 et 1"):
        run(df, resampling={"method": "smote", "sampling": 1.5, "k_neighbors": 5})
    imm = generate_immobilier()
    with pytest.raises(ValueError, match="classification"):
        run(imm, target="prix", resampling=SMOTE)
    with pytest.raises(ValueError, match="supervisé"):
        run_pipeline(imm, Config(learning_type="unsupervised"), kinds_of(imm), choices_for(imm, None), resampling=SMOTE)


def test_multiclass_auto_ok_but_numeric_ratio_refused():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x1": rng.normal(size=600), "x2": rng.normal(size=600),
                       "y": rng.choice(["a", "b", "c"], 600, p=[0.7, 0.2, 0.1])})
    res = run(df, target="y", resampling=SMOTE)
    assert res["train"]["y"].value_counts().nunique() == 1                             # 3 classes à parité
    with pytest.raises(ValueError, match="2 classes"):
        run(df, target="y", resampling={"method": "smote", "sampling": 0.5, "k_neighbors": 5})


def upload_fraude():
    buf = generate_fraude().to_csv(index=False).encode()
    return client.post("/api/datasets", files={"file": ("f.csv", buf, "text/csv")}).json()["dataset_id"]


def apply(did, **body):
    recs = client.get(f"/api/datasets/{did}/recommendations").json()
    choices = {f["feature"]: f["recommendation"] for f in recs["features"] if f["role"] == "feature"}
    return client.post(f"/api/datasets/{did}/apply", json={"choices": choices, **body})


def test_api_random_state_validation_and_smote_flow():
    did = upload_fraude()
    bad = client.put(f"/api/datasets/{did}/config", json={"learning_type": "supervised", "target": "is_fraud", "random_state": -1})
    assert bad.status_code == 422
    assert client.put(f"/api/datasets/{did}/config", json={"learning_type": "supervised", "target": "is_fraud", "random_state": 123}).status_code == 200
    r1 = apply(did, resampling=SMOTE)
    assert r1.status_code == 200, r1.text
    info = r1.json()["summary"]["resampling"]
    assert info["method"] == "smote" and info["random_state"] == 123 and info["n_synthetic"] > 0
    csv1 = client.get(f"/api/datasets/{did}/download/dataset?part=train").content
    csv2 = (apply(did, resampling=SMOTE), client.get(f"/api/datasets/{did}/download/dataset?part=train").content)[1]
    assert csv1 == csv2                                                                # même graine -> fichier identique octet pour octet
    assert len(pd.read_csv(io.BytesIO(csv1))) == info["n_after"]
    test = pd.read_csv(io.BytesIO(client.get(f"/api/datasets/{did}/download/dataset?part=test").content))
    assert len(test) == 200
    ws = load_workbook(io.BytesIO(client.get(f"/api/datasets/{did}/download/report").content))["Résumé"]
    text = " ".join(str(c.value) for row in ws.iter_rows() for c in row if c.value)
    assert "SMOTE" in text and "random_state = 123" in text


def test_api_errors_are_readable():
    did = upload_fraude()
    client.put(f"/api/datasets/{did}/config", json={"learning_type": "supervised", "target": "is_fraud"})
    r = apply(did, resampling={"method": "smote", "sampling": 5, "k_neighbors": 5})
    assert r.status_code == 422 and "entre 0 et 1" in r.json()["detail"]
    assert apply(did, resampling={"method": "smote", "sampling": "auto", "k_neighbors": 0}).status_code == 422      # k >= 1