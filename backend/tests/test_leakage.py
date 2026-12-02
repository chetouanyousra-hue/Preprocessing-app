"""Détection de la fuite de cible et des colonnes redondantes."""
import numpy as np
import pandas as pd

from app.analysis import run_recommendations
from app.demo_data import generate_fraude, generate_immobilier
from app.transform import Config, run_pipeline
from app.analysis import kinds_of


def feats(df, target):
    return {f["feature"]: f for f in run_recommendations(df, target)["features"]}


def types(f):
    return [a["type"] for a in f["anomalies"]]


def make_df(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    df = pd.DataFrame({
        "survived": y,
        "alive": np.where(y == 1, "yes", "no"),             # fuite parfaite de la cible
        "bruit": rng.choice(["a", "b", "c"], n),            # sans lien avec la cible
        "pclass": rng.integers(1, 4, n),
        "ville": rng.choice(["x", "y", "z", "w"], n),
    })
    df["classe"] = df["pclass"].map({1: "First", 2: "Second", 3: "Third"})      # copie 1:1 de pclass
    df["region"] = df["ville"].map({"x": "N", "y": "N", "z": "S", "w": "S"})    # déterminée par ville
    return df


def test_target_leakage_detected():
    f = feats(make_df(), "survived")
    assert "target_leakage" in types(f["alive"]) and f["alive"]["recommendation"]["action"] == "drop"
    assert f["bruit"]["recommendation"]["action"] == "keep" and "target_leakage" not in types(f["bruit"])


def test_redundant_copy_drops_text_keeps_numeric():
    f = feats(make_df(), "survived")
    assert f["classe"]["recommendation"]["action"] == "drop" and "redundant" in types(f["classe"])
    assert f["pclass"]["recommendation"]["action"] == "keep"


def test_functional_dependency_is_only_informative():
    f = feats(make_df(), "survived")
    assert "dependency" in types(f["region"]) and f["region"]["recommendation"]["action"] == "keep"


def test_no_false_positive_on_imbalanced_target():
    rng = np.random.default_rng(1)
    y = (rng.random(1000) < 0.05).astype(int)
    flip = rng.random(1000) < 0.03                      # prédicteur correct à 97 %, pas une fuite
    df = pd.DataFrame({"y": y, "f": np.where(flip, 1 - y, y), "autre": rng.choice(list("abc"), 1000)})
    assert "target_leakage" not in types(feats(df, "y")["f"])


def test_regression_leakage():
    rng = np.random.default_rng(2)
    prix = rng.uniform(100, 1000, 300)
    df = pd.DataFrame({"prix": prix, "prix_ttc": prix * 1.2, "surface": rng.uniform(20, 200, 300)})
    f = feats(df, "prix")
    assert "target_leakage" in types(f["prix_ttc"]) and "target_leakage" not in types(f["surface"])


def test_unsupervised_flags_copy_instead_of_leak():
    f = feats(make_df(), None)
    assert "redundant" in types(f["alive"]) and "target_leakage" not in types(f["alive"])


def test_no_false_alarm_on_demo_datasets():
    for df, target in ((generate_fraude(), "is_fraud"), (generate_immobilier(), "prix")):
        for f in feats(df, target).values():
            assert not {"target_leakage", "redundant"} & set(types(f)), f["feature"]


def test_recommended_choices_remove_leak_and_copies_from_output():
    df = make_df()
    recs = run_recommendations(df, "survived")
    choices = {f["feature"]: f["recommendation"] for f in recs["features"] if f["role"] == "feature"}
    res = run_pipeline(df, Config(target="survived"), kinds_of(df), choices)
    assert "alive" not in res["train"].columns and "classe" not in res["train"].columns
    assert "survived" in res["train"].columns