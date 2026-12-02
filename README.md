# Application web de Data Preprocessing & Cleaning

Importez un dataset (CSV / Excel), explorez-le, laissez l'application détecter les anomalies et recommander des
traitements **justifiés statistiquement**, choisissez (ou non) ces traitements, puis téléchargez le dataset transformé
et un rapport Excel.

**Stack :** React 18 (Vite, Recharts) · FastAPI · Pandas · Scikit-learn · OpenPyXL

```
preprocessing-app/
├── backend/
│   ├── app/
│   │   ├── main.py        # routes FastAPI
│   │   ├── analysis.py    # types, statistiques, anomalies, recommandations
│   │   ├── transform.py   # pipeline ajusté sur le train (anti data leakage)
│   │   ├── report.py      # rapport Excel
│   │   └── demo_data.py   # datasets synthétiques de test
│   ├── tests/             # 15 tests (moteur + API de bout en bout)
│   └── requirements.txt
├── frontend/              # interface React (4 onglets)
└── sample_data/           # CSV / XLSX de démonstration (synthétiques)
```

## Installation et lancement (Windows PowerShell)

Il faut **deux terminaux**, ouverts à la racine du projet.

**Terminal 1 : backend (port 8000)**
```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1          # si bloqué : Set-ExecutionPolicy -Scope Process Bypass
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --port 8000
```
Documentation interactive de l'API : http://localhost:8000/docs

**Terminal 2 : frontend (port 5173)**
```powershell
cd frontend
npm install
npm run dev
```
Ouvrez ensuite http://localhost:5173. Le frontend redirige automatiquement `/api` vers le backend.

> Le venv évite les conflits de versions avec les bibliothèques installées globalement.

## Utilisation

1. **Importation** : choisissez le fichier, puis le type d'apprentissage (supervisé avec variable cible, ou non supervisé) et la taille du test.
2. **Analyse exploratoire** : statistiques par variable, distributions, valeurs manquantes, outliers, corrélations, nuage de points.
3. **Preprocessing & cleaning** : pour chaque variable, anomalies détectées, recommandation avec justification, choix libre
   (accepter, changer, ne rien appliquer, supprimer) et aperçu **avant / après**.
4. **Exécution & export** : application du pipeline, contrôles, puis téléchargement du train, du test, du rapport Excel et du préprocesseur (`.joblib`).

## Ce que l'application détecte et propose

| Type de variable | Anomalies détectées | Traitements possibles |
|---|---|---|
| Numérique | manquants, outliers (IQR), asymétrie, variable discrète, valeurs négatives | imputation moyenne / médiane / mode / 0 / suppression des lignes ; bornage IQR ou percentiles ; standardisation, Min-Max, robuste, Yeo-Johnson |
| Catégorielle | manquants, variantes d'écriture (espaces, casse), modalités rares, cardinalité élevée | nettoyage du texte ; imputation mode / « Inconnu » ; one-hot, ordinal, fréquence |
| Date / heure (même stockées en texte) | type texte, dates invalides, manquants | extraction (année, mois, jour, jour de semaine, heure + sin/cos) |
| Identifiant / constante | unicité, variance nulle | suppression |
| Cible | manquants, classes déséquilibrées | aucune transformation ; split stratifié |
| Dataset | doublons, corrélations > 0,9 | suppression des doublons (optionnelle) |

Le type est **détecté automatiquement** : aucune colonne n'est codée en dur, l'application fonctionne sur n'importe quel dataset.

## Prévention du data leakage

1. Seules des opérations **sans état** sont faites avant le découpage (doublons, lignes sans cible, extraction de composantes de dates).
2. Le découpage train / test est ensuite fait (stratifié pour une classification).
3. Chaque transformateur (médiane, bornes IQR, moyenne / écart-type, catégories) est **ajusté sur le train uniquement** (`fit`), puis appliqué au test (`transform`).
4. En apprentissage non supervisé, il n'y a pas de découpage : les transformateurs sont ajustés sur l'ensemble du dataset, et l'application l'indique.

Les tests vérifient notamment que la médiane d'imputation est celle du train, et que les valeurs manquantes du test sont remplies avec cette médiane.

## Rapport Excel

Feuille **Résumé** (configuration, découpage, contrôles), feuille **Rapport par feature** (une ligne par variable : statistiques,
anomalies, recommandation et justification, choix de l'utilisateur, conformité à la recommandation, transformation réellement appliquée,
paramètres appris sur le train, colonnes produites) et feuille **Corrélations**.

## Tests

```powershell
cd backend
python -m pytest -q
```
Ils couvrent le moteur de transformation (y compris l'absence de fuite) et l'API de bout en bout : upload CSV et Excel, supervisé
(classification et régression) et non supervisé, aperçu, exports (CSV, Excel relu avec openpyxl, joblib) et cas d'erreur.

## Démonstration et validation

- **Dataset du TP1** (fraude bancaire) : importez votre `Dataset_Fraude_Bancaire_complete.csv`, cible `is_fraud`.
- **Second dataset** : `sample_data/demo_immobilier_synthetique.xlsx` (régression, dates ISO, casse / espaces, colonne constante, doublons).
  Les deux fichiers de `sample_data` sont **synthétiques** : pour votre rapport, utilisez aussi un vrai dataset public (par exemple Titanic).
- Regénérer les fichiers : `python ../sample_data/generate_demo_data.py` (depuis `backend`).

## Limites connues

- Les datasets sont gardés **en mémoire** : ils disparaissent à l'arrêt du serveur (suffisant pour un TP).
- Fichiers limités à 50 Mo ; le nuage de points est limité à 800 points tirés au hasard.
- Pas d'authentification ; ne pas exposer l'API sur Internet telle quelle.
- Les recommandations sont des **règles statistiques simples**, pas un avis métier : elles sont à valider avec le contexte des données.

## Historique des versions

- **1.5** : graine aléatoire (`random_state`) réglable à l'importation ; équilibrage des classes par **SMOTE** (onglet Export), appliqué au train uniquement, avec garde-fous (pas de valeur manquante, colonnes numériques, `k_neighbors` ajusté, lignes synthétiques réparées pour les one-hot) ; nouvelle dépendance `imbalanced-learn`.
- **1.4** : barre latérale, logo et nom **DataPrep**, favicon.
- **1.3** : thème sombre, annuler / rétablir, impression en PDF.
- **1.2** : corrections des identifiants et du rapport Excel, filtres et graphiques améliorés.
- **1.1** : détection de la fuite de cible et des colonnes redondantes.
- **1.0** : version initiale.
