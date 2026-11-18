"""Tests du moteur de transformation : correction + absence de data leakage."""
import numpy as np
import pandas as pd
import pytest

from app.analysis import kinds_of, run_recommendations
from app.demo_data import generate_fraude, generate_immobilier
from app.transform import Config, normalize_choice, preview_feature, run_pipeline, split_rows, prepare_rows


def recommended_choices(df, target):
    recs = run_recommendations(df, target)
    return {r["feature"]: r["recommendation"] for r in recs["features"] if r["role"] == "feature"}


def test_kind_detection_fraude():
    k = kinds_of(generate_fraude())
    assert k["transaction_id"] == "identifier" and k["client_id"] == "identifier"
    assert k["date"] == "datetime" and k["heure"] == "time"
    assert k["montant"] == "numeric" and k["devise"] == "categorical"


def test_pipeline_fraude_no_nan_and_stratified():
    df = generate_fraude()
    cfg = Config(target="is_fraud")
    kinds = kinds_of(df)
    res = run_pipeline(df, cfg, kinds, recommended_choices(df, "is_fraud"))
    tr, te = res["train"], res["test"]
    assert tr.shape[0] == 800 and te.shape[0] == 200
    assert list(tr.columns) == list(te.columns)
    assert res["summary"]["nan_remaining"] == 0
    assert res["summary"]["non_numeric_columns"] == []
    assert res["summary"]["stratified"] is True
    assert abs(tr["is_fraud"].mean() - te["is_fraud"].mean()) < 0.01   # même proportion de fraudes
    assert "transaction_id" not in tr.columns                           # identifiants supprimés


def test_no_data_leakage_median_learned_on_train_only():
    df = generate_fraude()
    cfg = Config(target="is_fraud")
    kinds = kinds_of(df)
    choices = {"montant": {"action": "keep", "impute": "median", "outliers": "none", "transform": "none"}}
    res = run_pipeline(df, cfg, kinds, choices)
    w, _ = prepare_rows(df, cfg, {})
    train, test, _ = split_rows(w, cfg)
    expected = train["montant"].median()
    assert res["applied"]["montant"]["learned"]["valeur_imputation"] == pytest.approx(expected)
    assert expected != pytest.approx(w["montant"].median())            # la médiane globale est différente
    # les NaN du test sont remplis avec la médiane du TRAIN
    nan_idx = test["montant"].isna()
    assert nan_idx.sum() > 0
    assert (res["test"].loc[nan_idx, "montant"] - expected).abs().max() < 1e-9


def test_scaler_fit_on_train_only():
    df = generate_fraude()
    cfg = Config(target="is_fraud")
    res = run_pipeline(df, cfg, kinds_of(df), {"score_risque_client": {"transform": "standard"}})
    w, _ = prepare_rows(df, cfg, {})
    train, _, _ = split_rows(w, cfg)
    assert res["train"]["score_risque_client"].mean() == pytest.approx(0, abs=1e-9)
    assert res["train"]["score_risque_client"].std(ddof=0) == pytest.approx(1, abs=1e-9)
    assert res["applied"]["score_risque_client"]["learned"]["moyenne"] == pytest.approx(train["score_risque_client"].mean())


def test_text_normalization_merges_variants():
    df = generate_fraude()
    res = run_pipeline(df, Config(target="is_fraud"), kinds_of(df),
                       {"lieu": {"normalize": "strip_lower", "impute": "constant_unknown", "transform": "onehot"}})
    cols = [c for c in res["train"].columns if c.startswith("lieu_")]
    assert "lieu_fès" in cols and "lieu_rabat" in cols and "lieu_Fès " not in cols
    assert len(cols) == 6   # 5 villes + Inconnu


def test_unsupervised_no_split_second_dataset():
    df = generate_immobilier()
    cfg = Config(learning_type="unsupervised", target=None, remove_duplicates=True)
    res = run_pipeline(df, cfg, kinds_of(df), recommended_choices(df, None))
    assert res["test"] is None
    assert res["summary"]["row_operations"]["duplicates_removed"] == 10
    assert res["summary"]["nan_remaining"] == 0
    assert "pays" not in res["train"].columns          # constante supprimée
    assert "id_annonce" not in res["train"].columns


def test_regression_second_dataset():
    df = generate_immobilier()
    cfg = Config(target="prix")
    res = run_pipeline(df, cfg, kinds_of(df), recommended_choices(df, "prix"))
    assert res["summary"]["stratified"] is False
    assert res["summary"]["nan_remaining"] == 0
    assert res["train"].shape[0] + res["test"].shape[0] == len(df)
    assert "prix" in res["train"].columns


def test_invalid_choice_rejected():
    with pytest.raises(ValueError):
        normalize_choice("categorical", {"transform": "standard"})
    with pytest.raises(ValueError):
        normalize_choice("identifier", {"transform": "onehot"})


def test_preview_returns_before_after():
    df = generate_fraude()
    out = preview_feature(df, Config(target="is_fraud"), kinds_of(df), "montant", {"impute": "median", "transform": "standard"})
    assert out["before"]["n_missing"] > 0
    assert out["after"]["montant"]["n_missing"] == 0
    assert out["fit_on"].startswith("800")


def test_do_nothing_keeps_column_untouched():
    df = generate_fraude()
    res = run_pipeline(df, Config(target="is_fraud"), kinds_of(df), {"devise": {}})
    assert res["applied"]["devise"]["applied"].startswith("Aucun traitement")
    assert res["train"]["devise"].isna().sum() > 0
