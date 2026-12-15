# model/ — artefacts attendus par l'application

Ce dossier est **vide par defaut** (seul ce README est versionne). Il doit recevoir
les fichiers produits par `notebooks/08_export_models.ipynb` (execution Kaggle).

## Contenu attendu

```
model/
├── hand_rf.pkl            Random Forest (500 arbres, balanced_subsample, seed 42)
├── hand_svm.pkl           SVM RBF (C=10, gamma='scale', class_weight=balanced)
├── scaler.pkl             StandardScaler ajuste sur le train (pour le SVM)
├── unet_resnet34.pt       poids du U-Net smp.Unet("resnet34")   [optionnel]
├── thresholds.json        seuils de decision choisis sur la validation (max F1)
└── samples/               [optionnel] images d'exemple
    ├── candle/
    ├── capsules/
    └── ...
```

## thresholds.json — format

```json
{
  "hand_rf": 0.242,
  "hand_svm": -0.152339,
  "unet": 0.5,
  "meta": {
    "seed": 42,
    "size": 256,
    "n_features": 1978,
    "source": "notebooks 02 et 05"
  }
}
```

- `hand_rf` : seuil sur `predict_proba(...)[:, 1]`
- `hand_svm` : seuil sur `decision_function(...)`
- `unet` : seuil de binarisation de la carte (0,5)

`thresholds.example.json` donne un exemple (valeurs du run de reference) ; il ne
remplace pas le fichier produit par le notebook 08.

## Verification

```bash
python app/inference.py
```

Doit afficher `random_forest: True`, `svm: True`, `unet: True` et la liste vide
d'erreurs.

## Note

Les poids ne sont **pas** versionnes dans Git (taille). Le notebook 08 produit un
`visa_models.zip` a decompresser ici.
