# model/ — artefacts de l'application

Contenu actuel :

| Fichier | Versionné | Taille | Rôle |
|---|---|---|---|
| `hand_rf.pkl` | oui | 9,5 Mo | Random Forest (500 arbres, `balanced_subsample`, seed 42) |
| `hand_svm.pkl` | oui | 23,8 Mo | SVM RBF (`C=10`, `class_weight=balanced`) |
| `scaler.pkl` | oui | 0,05 Mo | `StandardScaler` du SVM |
| `thresholds.json` | oui | — | seuils choisis sur la validation (max F1) |
| `samples/` | oui | 4,3 Mo | 24 images VisA du test (1 normale + 1 anomalie par catégorie) |
| `unet_resnet34.pt` | **non** | 98 Mo | U-Net `smp.Unet("resnet34")` — trop lourd pour Git |

## Origine des fichiers

- **Classifieurs** : réentraînés localement à partir de `hand_feats.npy` (10 821 × 1 978)
  et du split figé, parce que les `.pkl` exportés par Kaggle ne se chargent pas avec
  scikit-learn 1.10 (signature Cython de `sklearn.tree._tree.Tree`). Résultat identique
  au rapport : **AUROC 0,959** (RF) et **0,950** (SVM).
- **U-Net et `samples/`** : extraits de `visa_models.zip` produit par
  `notebooks/08_export_models.ipynb` (exécution Kaggle).

## Écarts de seuil assumés

`thresholds.json` contient les seuils recalculés sur ce poste :

| | Local (scikit-learn 1.10) | Kaggle (rapport) |
|---|---|---|
| `hand_rf` | 0,222 | 0,242 |
| `hand_svm` | −0,152300 | −0,152339 |

L'AUROC est identique ; seul le point de fonctionnement du RF glisse légèrement
(calibration différente entre versions). Les valeurs Kaggle sont conservées dans
`meta.reference_run_kaggle` pour la traçabilité.

## Si `unet_resnet34.pt` manque

L'application reste utilisable : la détection fonctionne, seule la carte du défaut
est désactivée. Pour le régénérer, exécuter `notebooks/08_export_models.ipynb` sur
Kaggle (~20 min), télécharger `visa_models.zip` et copier `unet_resnet34.pt` ici.

## Vérification

```bash
python app/inference.py     # etat des artefacts + seuils
```

Attendu : `random_forest: True`, `svm: True`, `unet: True`, `erreurs: []`.

## Format de `thresholds.json`

```json
{
  "hand_rf": 0.222,
  "hand_svm": -0.15230028684742591,
  "unet": 0.5,
  "meta": { "seed": 42, "size": 256, "n_features": 1978, "...": "..." }
}
```

- `hand_rf` : seuil sur `predict_proba(...)[:, 1]`
- `hand_svm` : seuil sur `decision_function(...)`
- `unet` : seuil de binarisation de la carte (0,5)
