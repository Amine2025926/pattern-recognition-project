# Projet RFVI — Détection d'anomalies industrielles (VisA)

Pipeline complet : EDA → baseline classique → représentations (ResNet/AE) → ensembles → CBIR + segmentation → évaluation.

## Notebooks

| Notebook | Contenu |
|---|---|
| `01_eda` | Exploration, split fixe (`seed=42`), contrôle de leakage |
| `02_baseline` | HOG + LBP + couleur, SVM / RF |
| `03_embeddings` | ResNet50 linear probing, kNN-normal, autoencoder |
| `04_ensembles` | Bagging OOB, XGBoost, stacking OOF |
| `05_specialized_cbir_segmentation` | CBIR + U-Net |
| `06_evaluation` | Tableau final, ROC/PR, analyse d'erreurs |

## Dataset

- **VisA** (Kaggle : `aminebelhadi12/visa-dataset`)
- Seed : `42`
- Split : `splits.csv` (généré une seule fois, puis rechargé)

## Exécution

Ordre d'exécution : `01` → `02` → `03` → `04` → `05` → `06`.

```bash
pip install -r requirements.txt
```

Lancer ensuite les notebooks dans l'ordre depuis le dossier `notebooks/`.

## Structure du projet

```
.
├── notebooks/          # 01_eda -> 06_evaluation
├── src/                # data.py, features.py, utils.py
├── results/            # sorties / prédictions (généré)
├── report/             # rapport
├── requirements.txt
└── README.md
```

## Équipe / rôles

(à remplir)
