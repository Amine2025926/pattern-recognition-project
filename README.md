# Détection d'anomalies industrielles sur VisA

M2 Pattern Recognition — Pipeline complet : EDA → baseline classique → représentations (ResNet/AE) → ensembles → CBIR + segmentation → évaluation.

L'objectif : décider si une image d'objet industriel est **normale** ou **anormale** (défaut), localiser le défaut, et retrouver des images similaires.

## Dataset

- **VisA** (Kaggle : `aminebelhadi12/visa-dataset`) : 10 821 images, 12 catégories, 11,1 % d'anomalies
- Défauts très petits : surface médiane **0,18 %** de l'image (~30 pixels)
- **Split stratifié** (catégorie × label) 70/15/15, `seed=42`, généré une seule fois → `splits.csv`
- **Contrôle de leakage** : empreintes MD5 → 0 doublon exact, 0 image partagée entre splits
- **Seuil** choisi sur `val` (max F1), **évaluation sur `test`** uniquement

## Résultats (test : 1 624 images, 180 anomalies)

| Méthode | Famille | AUROC | PR-AUC | F1 |
|---|---|---|---|---|
| Random Forest (HOG+LBP+couleur) | Baseline | **0,959** | 0,784 | 0,679 |
| SVM RBF (HOG+LBP+couleur) | Baseline | 0,950 | 0,785 | **0,728** |
| Stacking (OOF) | 2. Ensembles | 0,935 | 0,738 | 0,682 |
| XGBoost | 2. Ensembles | 0,933 | 0,738 | 0,675 |
| Bagging (300 arbres) | 2. Ensembles | 0,926 | 0,644 | 0,611 |
| ResNet50 + linear probing | 1. Représentations | 0,913 | 0,699 | 0,621 |
| SSL SimCLR + linear probing (optionnel) | 1. Représentations | 0,869 | 0,589 | 0,480 |
| kNN aux normales | 1. Représentations | 0,731 | 0,340 | 0,285 |
| U-Net ResNet34 (max proba) | 3. Spécialisé | 0,617* | 0,375 | 0,360 |
| Autoencodeur (reconstruction) | 1. Représentations | 0,593 | 0,178 | 0,278 |

\* U-Net non déterministe (GPU) : AUROC 0,602 à 0,650 selon le run. IoU 0,086, Dice 0,123.

Ces valeurs sont celles du run cité dans le rapport. `results/final_table.csv` provient
d'une exécution ultérieure : mêmes modèles, écarts ≤ 0,008 (variabilité d'ordonnancement
des ensembles ; les modèles classiques varient de moins de 0,003).

**Constat principal** : la baseline classique bat les modèles profonds. Les défauts minuscules sont perdus lors du redimensionnement à 224/256 px. L'analyse de segmentation le confirme : l'IoU est ~8× meilleur sur les grands défauts que sur les petits.

Tableau complet avec intervalles de confiance bootstrap : [`results/final_table.csv`](results/final_table.csv).

## Notebooks

| Notebook | Contenu | Inputs Kaggle |
|---|---|---|
| `01_eda` | Exploration, split fixe (`seed=42`), contrôle de leakage, PCA | `visa-dataset` |
| `02_baseline` | HOG + LBP + couleur → SVM / Random Forest | `visa-dataset` + split |
| `03_embeddings` | ResNet50 linear probing, kNN-normal, autoencodeur | `visa-dataset` + split |
| `04_ensembles` | Bagging OOB, XGBoost, stacking OOF | `visa-dataset` + split |
| `05_specialized_cbir_segmentation` | CBIR + U-Net (segmentation) | `visa-dataset` + split |
| `06_evaluation` | Tableau final, ROC/PR, AUROC/catégorie, analyse d'erreurs | `visa-dataset` + split |
| `07_ssl_simclr` | SimCLR (ResNet50 *from scratch*, NT-Xent) + sonde linéaire — **optionnel** | `visa-dataset` + split |
| `08_export_models` | Exporte les modèles pour l'app (`visa_models.zip`) | `visa-dataset` + split |

GPU recommandé pour `03`, `05` et `07` ; `01`, `02`, `04`, `06` tournent sur CPU.

## Figures

Toutes les figures sont dans [`results/figures/`](results/figures) (19 figures, organisées par famille) :
`eda/`, `baseline/`, `embeddings/`, `ensembles/`, `segmentation/`, `evaluation/`, `ssl/`, `cbir/`.

## Application de démonstration (Streamlit)

Tester le pipeline sur une photo, sans Kaggle :

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

Sous Windows, un double-clic sur `run_app.bat` suffit (installe le serveur et ouvre
le navigateur sur http://localhost:8501).

- **Détection** : calcule les 1 978 descripteurs (HOG + LBP + couleur) et applique la
  baseline (Random Forest ou SVM) → verdict *conforme* / *anomalie* avec score et seuil.
- **Localisation** : carte du défaut superposée à l'image (U-Net), si
  `app/model/unet_resnet34.pt` est présent.
- **Résultats** : tableau final et figures du projet (toujours disponibles).

Les artefacts sont dans `app/model/` : Random Forest, SVM, scaler, seuils et 24 images
d'exemple sont versionnés ; le U-Net (98 Mo) reste local. Pour le régénérer, exécuter
`notebooks/08_export_models.ipynb` sur Kaggle et copier `unet_resnet34.pt` dans
`app/model/`. Détails : [`app/README.md`](app/README.md).

## Structure du projet

```
.
├── app/                # application Streamlit (détection + localisation)
│   ├── app.py
│   ├── features.py     # descripteurs 1 978 dims (notebook 02)
│   ├── inference.py
│   ├── requirements.txt
│   └── model/          # artefacts (hand_rf.pkl, hand_svm.pkl, scaler.pkl,
│                       #   thresholds.json, samples/ ; U-Net local non versionné)
├── notebooks/          # 01_eda → 06_evaluation, 07_ssl_simclr (option), 08_export_models
├── src/                # data.py, features.py, utils.py
├── results/            # splits.csv, final_table.csv, preds_*.csv
│   └── figures/        # 19 figures par famille (8 sous-dossiers)
├── report/             # Rapport_VisA_final.docx + Rapport_VisA_final.pdf
├── slides/             # Soutenance_VisA_12slides.pptx (12 diapositives)
├── SYNTHESE.md         # résumé méthodes / modèles / métriques
├── run_app.bat         # lanceur Windows de la démo
├── requirements.txt
└── README.md
```

## Exécution

```bash
pip install -r requirements.txt
```

Puis, sur Kaggle : ajouter `visa-dataset` en input. Exécuter `01_eda` une première fois pour générer `splits.csv`, l'exporter comme dataset (ex. `visa-split-42`), puis l'ajouter en input des notebooks `02` → `06` et les lancer dans l'ordre.

## Limites et perspectives

- Un seul split (intervalles bootstrap uniquement) ; seuil sensible au jeu de validation
- Résolution = goulot d'étranglement → patches haute résolution, méthodes multi-échelle (PatchCore)
- U-Net / autoencodeur non déterministes sur GPU (variance documentée dans le rapport)

## Équipe / rôles

- **Belhadi Mohamed El Amine** — notebooks 01 (EDA + split), 02 (baseline), 05 (CBIR + segmentation)
- **Boudjenah Lyes** — notebooks 03 (embeddings), 04 (ensembles), 06 (évaluation)
