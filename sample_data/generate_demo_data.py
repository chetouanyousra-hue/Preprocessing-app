"""Génère les jeux de données SYNTHÉTIQUES de démonstration.

Usage (depuis le dossier backend) :  python ../sample_data/generate_demo_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.demo_data import generate_fraude, generate_immobilier  # noqa: E402

out = Path(__file__).resolve().parent
generate_fraude().to_csv(out / "demo_fraude_synthetique.csv", index=False)
immo = generate_immobilier()
immo.to_csv(out / "demo_immobilier_synthetique.csv", index=False)
immo.to_excel(out / "demo_immobilier_synthetique.xlsx", index=False)
print("Fichiers écrits dans", out)
