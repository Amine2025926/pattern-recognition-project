# Figures du Projet VisA

Ce dossier contient toutes les figures générées par les notebooks.

## Structure

```
figures/
├── eda/                    # Exploration de données (01_eda.ipynb)
├── baseline/               # Résultats baseline (02_baseline.ipynb)
├── embeddings/             # Visualisations embeddings (03_embeddings.ipynb)
├── ensembles/              # Résultats ensembles (04_ensembles.ipynb)
├── segmentation/           # Résultats segmentation (05_specialized.ipynb)
├── evaluation/             # Évaluation finale (06_evaluation.ipynb)
├── ssl/                    # Résultats SSL (07_ssl_simclr.ipynb)
└── cbir/                   # CBIR (05_specialized.ipynb)
```

## Téléchargement depuis Kaggle

1. Va sur Kaggle et ouvre chaque notebook
2. Dans la section **Output**, télécharge les fichiers `.png`
3. Place-les dans le bon dossier (voir README de chaque dossier)

## Liste complète des figures

| Fichier | Notebook | Description |
|---------|----------|-------------|
| `eda/eda_class_balance.png` | 01 | Balance des classes par catégorie |
| `eda/eda_examples.png` | 01 | Exemples images normales/anormales |
| `eda/eda_defect_size.png` | 01 | Distribution taille défauts |
| `eda/eda_pca.png` | 01 | PCA des images |
| `baseline/baseline_conf_roc.png` | 02 | Confusion matrix + ROC baseline |
| `embeddings/ae_training.png` | 03 | Courbe training Autoencoder |
| `embeddings/tsne_resnet.png` | 03 | t-SNE des embeddings ResNet50 |
| `ensembles/bagging_oob.png` | 04 | Bagging OOB |
| `ensembles/xgboost_importance.png` | 04 | Feature importance XGBoost |
| `ensembles/stacking_weights.png` | 04 | Poids stacking |
| `segmentation/unet_training.png` | 05 | Courbe training U-Net |
| `segmentation/seg_examples.png` | 05 | Exemples segmentation |
| `segmentation/seg_size_analysis.png` | 05 | Analyse taille défauts |
| `evaluation/roc_pr.png` | 06 | Courbes ROC/PR tous modèles |
| `evaluation/pr_curves.png` | 06 | Courbes PR détaillées |
| `evaluation/auroc_per_category.png` | 06 | AUROC par catégorie |
| `evaluation/error_examples.png` | 06 | Exemples erreurs FN/FP |
| `ssl/ssl_training_curve.png` | 07 | Courbe training SimCLR |
| `cbir/cbir_examples.png` | 05 | Exemples CBIR |
