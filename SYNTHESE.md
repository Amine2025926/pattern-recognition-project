# Synthèse — méthodes, modèles et métriques

Récapitulatif complet du projet : ce qui a été testé, avec quels réglages, et ce que
ça donne sur le test. Chiffres issus du run de référence cité dans le rapport
(`Rapport_VisA`), sauf mention contraire.

---

## 1. Données et protocole

| Élément | Valeur |
|---|---|
| Jeu de données | VisA (Visual Anomaly, Zou et al., ECCV 2022) — copie Kaggle `aminebelhadi12/visa-dataset` |
| Images | **10 821** · 9 621 normales / **1 200 anomalies (11,1 %)** |
| Catégories | 12 objets : candle, capsules, cashew, chewinggum, fryum, macaroni1, macaroni2, pcb1–pcb4, pipe_fryum |
| Anomalies par catégorie | 100 (équilibre parfait entre catégories) |
| Résolution typique | ≈ 1 500 × 1 000 px |
| Masques pixel | 300 masques de défaut fournis |
| Taille des défauts | **médiane 0,18 %** de l'image · moyenne 0,91 % · minimum 0,002 % |
| Découpage | 70 / 15 / 15 %, stratifié par *(catégorie × label)*, graine 42 |
| Effectifs | 7 574 train · 1 623 validation · **1 624 test (180 anomalies)** |
| Fuites | empreinte MD5 de chaque image : 0 doublon exact, 0 image partagée entre splits |
| Seuil de décision | maximisant le **F1 sur la validation**, appliqué une seule fois au test |
| Métriques | AUROC, PR-AUC, F1, précision, rappel (+ IoU/Dice, précision@k, IC 95 % bootstrap) |
| Écarté | l'**accuracy** (88,9 % de normales la rend trompeuse) |

---

## 2. Baseline — descripteurs artisanaux (1 978 dimensions)

| Descripteur | Dim. | Réglages exacts | Ce qu'il capture |
|---|---|---|---|
| HOG | 1 764 | 9 orientations, cellules 16×16, blocs 2×2, sur gris 128×128 | contours, ruptures de forme (fissures, pièces cassées) |
| LBP | 160 | `uniform`, P=8, R=1, grille 4×4, 10 bins par bloc | micro-texture (rayures, altérations de surface) |
| Couleur | 48 | histogramme 16 bins × 3 canaux, normalisé | taches, changements chromatiques |
| Statistiques | 6 | moyenne + écart-type RGB / 255 | teinte et contraste globaux |

Images redimensionnées en 256×256 (bilinéaire). Classifieurs :

| Modèle | Réglages |
|---|---|
| SVM RBF | `C=10`, `gamma='scale'`, `class_weight='balanced'`, entrée standardisée |
| Random Forest | 500 arbres, `class_weight='balanced_subsample'`, graine 42 |
| Régression logistique | `class_weight='balanced'` (variante de contrôle) |

---

## 3. Les quatre familles comparées

| Famille | Méthodes | Réglages clés |
|---|---|---|
| **Baseline** | SVM RBF, Random Forest, LogReg | voir ci-dessus |
| **1. Représentations apprises** | ResNet50 + sonde linéaire · kNN aux normales · autoencodeur · SimCLR + sonde | ResNet50 ImageNet V2, 224 px, plongements 2 048 d, LogReg `C=0,1` · kNN = distance au plus proche normal de la même catégorie · AE convolutif 3→32→64→128→256→64, 20 époques, MSE, entraîné sur les normales, score = erreur de reconstruction · SimCLR sur 6 734 normales, 20 époques (perte 3,94 → 2,06) |
| **2. Ensembles** | Bagging, XGBoost, Stacking OOF | entrée = PCA 128 (ResNet50) ⊕ PCA 64 (descripteurs) = **192 d** · Bagging 300 arbres (souche `DecisionTree` équilibrée), erreur OOB · XGBoost 600 arbres max, `lr=0,05`, profondeur 5, `subsample=0,8`, `colsample=0,6`, `scale_pos_weight`, early stopping 40 sur `aucpr` (meilleure itération : 518) · Stacking 5-fold `StratifiedKFold`, modèles de base LR + RF + XGB, méta-modèle LogReg équilibrée (poids appris : RF 7,2 · XGB 3,9 · LR 1,8) |
| **3. Modules spécialisés** | U-Net (segmentation) · CBIR | U-Net `resnet34` ImageNet, 256×256, 12 époques, BCE + Dice, AdamW `3e-4`, batch 16, flips ; **score image = max de la carte** · CBIR : plongements ResNet50, voisins par similarité |

---

## 4. Résultats sur le test (1 624 images, 180 anomalies)

| Méthode | Famille | AUROC | PR-AUC | F1 | Préc. | Rappel |
|---|---|---|---|---|---|---|
| **Random Forest** (HOG+LBP+couleur) | Baseline | **0,959** | 0,784 | 0,679 | 0,731 | 0,633 |
| SVM RBF (HOG+LBP+couleur) | Baseline | 0,950 | 0,785 | **0,728** | 0,759 | 0,700 |
| Stacking (OOF) | 2. Ensembles | 0,935 | 0,738 | 0,682 | 0,718 | 0,650 |
| XGBoost | 2. Ensembles | 0,933 | 0,738 | 0,675 | 0,722 | 0,633 |
| Bagging (300 arbres) | 2. Ensembles | 0,926 | 0,644 | 0,611 | 0,573 | 0,656 |
| ResNet50 + sonde linéaire | 1. Représentations | 0,913 | 0,699 | 0,621 | 0,573 | 0,678 |
| SimCLR + sonde linéaire (optionnel) | 1. Représentations | 0,869 | 0,589 | 0,480 | — | — |
| kNN aux normales | 1. Représentations | 0,731 | 0,340 | 0,285 | 0,259 | 0,317 |
| **U-Net** (score image = max proba) | 3. Spécialisé | 0,617 \* | 0,375 | 0,360 | 0,510 | 0,278 |
| Autoencodeur (reconstruction) | 1. Représentations | 0,593 | 0,178 | 0,278 | 0,245 | 0,322 |

\* U-Net non déterministe (GPU) sur 3 exécutions : **AUROC 0,602–0,650**, IoU test 0,057–0,086.

Intervalles de confiance 95 % (bootstrap) : RF **[0,947 ; 0,970]**, SVM **[0,934 ; 0,962]**.

> **Variabilité d'exécution** : `results/final_table.csv` (exécution postérieure) donne
> stacking F1 0,689 · XGB 0,935 / 0,745 / 0,667 · bagging 0,612 · AE 0,590 / 0,179 / 0,292.
> Écarts ≤ 0,008 sur les ensembles, < 0,003 sur les modèles classiques. Les deux runs
> sont réels ; le rapport cite le premier.

> **SSL (optionnel)** : le pré-entraînement contrastif est **stochastique**.
> Le run cité par le rapport donne **0,869** ; les prédictions archivées
> (`results/preds_ssl_linprobe.csv`, `ssl_emb.npy`) donnent **0,812**
> (macro AUROC par catégorie : 0,781). La conclusion ne bouge pas :
> SSL < ResNet50/ImageNet (0,913) < Random Forest (0,959).

---

## 5. Segmentation et recherche d'images

| Segmentation (U-Net) | IoU | Dice |
|---|---|---|
| Validation | 0,076 | 0,112 |
| Test | **0,086** | **0,123** |

| Taille du défaut (terciles) | Surface moyenne | IoU |
|---|---|---|
| Petits | 0,047 % | 0,020 |
| Moyens | 0,226 % | 0,067 |
| Grands | 1,003 % | **0,168** |

→ **IoU ×8** entre grands et petits défauts : le goulot d'étranglement est la
résolution, pas la capacité du réseau.

| CBIR (plongements ResNet50) | Même catégorie | Même label |
|---|---|---|
| Précision@1 | **1,000** | **0,906** |
| Précision@5 | 1,000 | 0,896 |
| Précision@10 | 1,000 | 0,888 |

→ La catégorie est toujours retrouvée ; le label plafonne au niveau du taux de
normales (≈ 0,89), donc le CBIR seul n'apporte pas d'information de défaut.

---

## 6. Analyse d'erreurs (Random Forest, meilleur modèle)

- **66 faux négatifs** — capsules 15 · pcb3 13 · macaroni2 9 : défauts invisibles à 256 px.
- **42 faux positifs** — pcb1 16 · macaroni1 7 : images visuellement normales à cette échelle, annotations peut-être imparfaites.
- Le rappel (0,633) est le point faible : à seuil F1-max, on privilégie la précision.

---

## 7. Conclusion en trois phrases

1. Le découpage figé, les seuils choisis sur validation et les métriques adaptées au
   déséquilibre rendent la comparaison honnête et reproductible.
2. La **baseline classique (RF, 0,959)** devance toutes les approches profondes :
   un défaut de 0,18 % de la surface est dilué par le redimensionnement à 224/256 px
   et par le pooling global.
3. Les modules spécialisés confirment le diagnostic (IoU ×8 selon la taille) et
   ouvrent les perspectives : patchs haute résolution, PatchCore, DINO, fine-tuning.

---

## 8. Reproduire et démontrer

| Besoin | Où |
|---|---|
| Notebooks 01 → 06, 07 (SSL optionnel) et 08 (export modèles) | `notebooks/` |
| Split figé et tableau final | `results/splits.csv`, `results/final_table.csv` |
| 19 figures | `results/figures/` (8 sous-dossiers) |
| Rapport | `report/` · Slides : `slides/` |
| Application de démo (photo → verdict + carte du défaut) | `run_app.bat` ou `streamlit run app/app.py` |
