"""Corrections : identifiants dans l'EDA, distributions discrètes, rôle et hauteur de lignes du rapport Excel."""
import io

from openpyxl import load_workbook

from app.analysis import kinds_of, run_eda, run_recommendations
from app.demo_data import generate_fraude
from app.report import MAX_ROW_HEIGHT, build_report
from app.transform import Config, run_pipeline


def eda_features():
    return {f["name"]: f for f in run_eda(generate_fraude(), "is_fraud")["features"]}


def test_identifier_has_no_chart_and_no_rare_modalities():
    f = eda_features()["transaction_id"]
    assert f["distribution"]["type"] == "none" and f["distribution"]["items"] == []
    assert "n_rare" not in f["stats"] and len(f["stats"]["examples"]) == 3


def test_discrete_integers_use_exact_bars():
    feats = eda_features()
    score = feats["score_risque_client"]["distribution"]
    assert score["type"] == "categorical" and [i["label"] for i in score["items"]] == [str(k) for k in range(1, 11)]
    target = feats["is_fraud"]["distribution"]
    assert target["type"] == "categorical" and [i["label"] for i in target["items"]] == ["0", "1"]
    assert feats["montant"]["distribution"]["type"] == "numeric"          # continu : histogramme


def test_report_roles_and_row_heights():
    df = generate_fraude()
    recs = run_recommendations(df, "is_fraud")
    choices = {f["feature"]: f["recommendation"] for f in recs["features"] if f["role"] == "feature"}
    res = run_pipeline(df, Config(target="is_fraud"), kinds_of(df), choices)
    ws = load_workbook(io.BytesIO(build_report("f.csv", len(df), recs, res, "classification", None)))["Rapport par feature"]
    roles = {ws.cell(row=r, column=1).value: ws.cell(row=r, column=2).value for r in range(2, ws.max_row + 1)}
    assert roles["transaction_id"] == "Identifiant (exclu)" and roles["client_id"] == "Identifiant (exclu)"
    assert roles["is_fraud"] == "Cible" and roles["montant"] == "Variable explicative"
    heights = [ws.row_dimensions[r].height for r in range(2, ws.max_row + 1)]
    assert max(heights) <= MAX_ROW_HEIGHT and min(heights) >= 15