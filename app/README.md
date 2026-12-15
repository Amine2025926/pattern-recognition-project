# Application de demonstration — VisA

Interface Streamlit pour tester le pipeline sur une photo :

1. **Detection** — calcule les 1 978 descripteurs (HOG + LBP + couleur) et applique
   la baseline (Random Forest ou SVM). Verdict : *conforme* / *anomalie*, avec score
   et seuil.
2. **Localisation** — si les poids du U-Net sont presents, affiche la carte de
   probabilite du defaut superposee a l'image.
3. **Resultats** — tableau final et figures du projet (fonctionne sans modeles).

## Demarrage rapide

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

Puis ouvrir http://localhost:8501

## Fichiers de modeles (obligatoires pour la detection)

L'app lit `app/model/` :

| Fichier | Contenu |
|---|---|
| `hand_rf.pkl` | Random Forest (500 arbres, `balanced_subsample`, seed 42) |
| `hand_svm.pkl` | SVM RBF (`C=10`, `class_weight=balanced`) |
| `scaler.pkl` | `StandardScaler` associe au SVM |
| `unet_resnet34.pt` | poids du U-Net (`smp.Unet("resnet34")`) — optionnel |
| `thresholds.json` | seuils choisis sur la validation (max F1) |
| `samples/` | (optionnel) images d'exemple : `samples/<categorie>/*.jpg` |

### Comment les obtenir

1. Ouvrir `notebooks/08_export_models.ipynb` sur **Kaggle** (GPU T4).
2. Ajouter en input : `visa-dataset` + le dataset contenant `splits.csv`.
3. Executer toutes les cellules (~15-25 min).
4. Telecharger `visa_models.zip` depuis l'onglet *Output*.
5. Decompresser son contenu **directement dans** `app/model/`.

Verification :

```bash
python app/inference.py
```

Affiche l'etat des artefacts (charges / manquants) et les seuils.

## Structure

```
app/
├── app.py            interface Streamlit
├── features.py       descripteurs 1 978 dims (reproduction du notebook 02)
├── inference.py      chargement des modeles + scores + carte U-Net
├── requirements.txt
├── model/            artefacts (RF, SVM, seuils, samples, U-Net local)
└── README.md
```

## Notes

- `features.py` doit rester **strictement aligne** avec le notebook 02 : toute
  modification invalide les modeles exportes.
- Sans `unet_resnet34.pt`, la detection fonctionne mais la carte est desactivee.
- `segmentation-models-pytorch` n'est necessaire que pour la carte.
