"""Jeux de données SYNTHÉTIQUES, uniquement pour tester l'application.

- `generate_fraude()`     : même structure que le dataset de fraude bancaire du TP1 (classification déséquilibrée).
- `generate_immobilier()` : second dataset très différent (régression, dates ISO, casse/espaces, colonne constante)
                            pour vérifier la généricité de l'application.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def generate_fraude(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.to_datetime("2025-07-01") + pd.to_timedelta(rng.integers(0, 92, n), unit="D")
    hh, mm, ss = rng.integers(0, 24, n), rng.integers(0, 60, n), rng.integers(0, 60, n)
    df = pd.DataFrame({
        "transaction_id": [f"T{i:06d}" for i in range(1, n + 1)],
        "client_id": [f"C{c}" for c in rng.integers(1000, 9000, n)],
        "date": days.strftime("%d/%m/%Y"),
        "heure": [f"{h:02d}:{m:02d}:{s:02d}" for h, m, s in zip(hh, mm, ss)],
        "montant": rng.uniform(50, 10000, n).round(2),
        "devise": rng.choice(["MAD", "EUR", "USD"], n, p=[0.6, 0.27, 0.13]),
        "type_transaction": rng.choice(["paiement en ligne", "retrait", "virement"], n, p=[0.52, 0.28, 0.20]),
        "lieu": rng.choice(["Casablanca", "Fès", "Rabat", "Tanger", "Marrakech"], n),
        "canal": rng.choice(["en ligne", "guichet", "carte", "application mobile"], n),
        "moyen_paiement": rng.choice(["Visa", "Amex", "Cash", "MasterCard"], n),
        "categorie_commerce": rng.choice(["voyage", "santé", "électronique", "mode", "alimentaire"], n),
        "device_utilise": rng.choice(["ATM", "Web", "iOS", "Android"], n),
        "score_risque_client": rng.integers(1, 11, n),
        "is_fraud": (rng.random(n) < 0.05).astype(int),
    })
    for col in ("montant", "devise", "lieu", "moyen_paiement"):
        df.loc[rng.choice(n, int(n * 0.05), replace=False), col] = np.nan
    # quelques libellés sales pour exercer le nettoyage du texte
    idx = rng.choice(df.index[df["lieu"].notna()], 20, replace=False)
    df.loc[idx[:10], "lieu"] = "Fès "
    df.loc[idx[10:], "lieu"] = "rabat"
    return df


def generate_immobilier(n: int = 800, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    surface = rng.lognormal(4.3, 0.45, n).round(1)
    surface[rng.choice(n, 15, replace=False)] *= 6                       # valeurs extrêmes
    ville = rng.choice(["Tanger", "Tétouan", "Rabat", "Casablanca"], n, p=[0.3, 0.2, 0.2, 0.3])
    premium = pd.Series(ville).map({"Tanger": 9000, "Tétouan": 7000, "Rabat": 11000, "Casablanca": 13000}).to_numpy()
    annee = rng.integers(1980, 2024, n).astype(float)
    prix = (surface * premium * (1 + (annee - 1980) / 200) + rng.normal(0, 40000, n)).round(0)
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D")
    df = pd.DataFrame({
        "id_annonce": [f"A-{i:04d}" for i in range(1, n + 1)],
        "pays": "Maroc",
        "date_annonce": dates.strftime("%Y-%m-%d"),
        "ville": ville,
        "surface_m2": surface,
        "nb_pieces": np.clip((surface / 25).round() + rng.integers(-1, 2, n), 1, 8),
        "annee_construction": annee,
        "etat": rng.choice(["neuf", "bon", "à rénover"], n, p=[0.25, 0.5, 0.25]),
        "prix": prix,
    })
    df.loc[rng.choice(n, int(n * 0.06), replace=False), "surface_m2"] = np.nan
    df.loc[rng.choice(n, int(n * 0.12), replace=False), "etat"] = np.nan
    df.loc[rng.choice(n, int(n * 0.03), replace=False), "annee_construction"] = np.nan
    j = rng.choice(n, 40, replace=False)
    df.loc[j[:20], "ville"] = df.loc[j[:20], "ville"].str.lower()
    df.loc[j[20:], "ville"] = " " + df.loc[j[20:], "ville"]
    df = pd.concat([df, df.sample(10, random_state=1)], ignore_index=True)  # 10 doublons
    return df
