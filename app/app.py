"""Application de demonstration — Detection d'anomalies industrielles (VisA).

Lancement :
    streamlit run app/app.py

Deux modes :
  * DETECTION  : upload d'une photo -> score de la baseline (RF / SVM) -> verdict
                 + carte du defaut (U-Net) si les poids sont presents.
  * RESULTATS  : tableau final, courbes ROC/PR, analyse d'erreurs (toujours dispo).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from features import SIZE, handcrafted_from_array, load_img_from_bytes
from inference import ModelBundle

APP_DIR = Path(__file__).resolve().parent
REPO_DIR = APP_DIR.parent
RESULTS_DIR = REPO_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"

st.set_page_config(
    page_title="VisA — Detection d'anomalies",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- data
METHOD_LABELS = {
    "hand_rf": "Random Forest (HOG+LBP+couleur)",
    "hand_svm": "SVM RBF (HOG+LBP+couleur)",
    "stacking": "Stacking OOF",
    "xgboost": "XGBoost",
    "bagging": "Bagging (300 arbres)",
    "resnet_linprobe": "ResNet50 + sonde lineaire",
    "knn_normal": "kNN aux normales",
    "unet": "U-Net ResNet34",
    "ae_recon": "Autoencodeur",
}


@st.cache_resource(show_spinner=False)
def get_bundle() -> ModelBundle:
    return ModelBundle()


@st.cache_data(show_spinner=False)
def compute_features(raw: bytes) -> np.ndarray:
    return handcrafted_from_array(load_img_from_bytes(raw, SIZE), SIZE)


@st.cache_data(show_spinner=False)
def load_final_table() -> pd.DataFrame | None:
    fp = RESULTS_DIR / "final_table.csv"
    if not fp.exists():
        return None
    df = pd.read_csv(fp, index_col=0)
    df.index = [METHOD_LABELS.get(i, i) for i in df.index]
    return df


def overlay_heatmap(orig: np.ndarray, prob: np.ndarray, alpha: float = 0.5,
                    seuil: float = 0.12) -> np.ndarray:
    """Superpose la carte de probabilite (0..1) sur l'image d'origine.

    Seules les zones ou la probabilite depasse `seuil` sont colorisees : le fond
    reste l'image d'origine, ce qui rend le defaut beaucoup plus lisible.
    """
    h, w = orig.shape[:2]
    try:
        resample = Image.Resampling.BILINEAR
    except AttributeError:  # pragma: no cover
        resample = Image.BILINEAR
    p = np.asarray(
        Image.fromarray((np.clip(prob, 0, 1) * 255).astype(np.uint8)).resize((w, h), resample)
    ) / 255.0
    try:
        import matplotlib.cm as cm

        heat = (cm.turbo(p)[..., :3] * 255).astype(np.float32)
    except Exception:  # pragma: no cover
        heat = np.stack([p * 255.0] * 3, axis=-1).astype(np.float32)

    out = orig.astype(np.float32).copy()
    active = p >= seuil
    out[active] = (1 - alpha) * out[active] + alpha * heat[active]
    return np.clip(out, 0, 255).astype(np.uint8)


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


# --------------------------------------------------------------------------- header
st.title("🔍 Detection d'anomalies industrielles — VisA")
st.caption(
    "M2 I2A — Reconnaissance de formes · baseline HOG+LBP+couleur (Random Forest, AUROC 0,959) "
    "· localisation par U-Net"
)

bundle = get_bundle()

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Parametres")

    method = st.radio(
        "Classifieur",
        options=["rf", "svm"],
        format_func=lambda m: "Random Forest" if m == "rf" else "SVM RBF",
        index=0,
    )

    show_heat = st.checkbox("Afficher la carte du defaut (U-Net)", value=True)

    st.divider()
    st.subheader("Etat des modeles")
    st.write(f"{'✅' if bundle.rf is not None else '❌'} `hand_rf.pkl`")
    st.write(f"{'✅' if bundle.svm is not None and bundle.scaler is not None else '❌'} `hand_svm.pkl` + `scaler.pkl`")
    st.write(f"{'✅' if bundle.has_unet else '❌'} `unet_resnet34.pt`")
    st.write(f"{'✅' if bundle.thresholds else '❌'} `thresholds.json`")

    if bundle.thresholds:
        with st.expander("Seuils charges"):
            st.json({k: v for k, v in bundle.thresholds.items() if k != "meta"})
            st.caption(
                "Seuils recalculés sur la validation de ce poste (scikit-learn 1.10). "
                "L'exécution Kaggle du rapport donne 0,242 pour le Random Forest "
                "(écart de calibration, AUROC identique : 0,959)."
            )

    if bundle.errors:
        with st.expander("Details / erreurs"):
            for e in bundle.errors:
                st.write("•", e)

    st.divider()
    if not bundle.has_baseline:
        st.caption(
            "Sans fichiers de modeles, l'onglet **Detection** est desactive mais "
            "l'onglet **Resultats** reste utilisable. Voir `app/model/README.md`."
        )
    elif not bundle.has_unet:
        st.caption(
            "Détection active. La carte du défaut nécessite `unet_resnet34.pt` "
            "(voir `app/model/README.md`)."
        )

# --------------------------------------------------------------------------- tabs
tab_detect, tab_results, tab_protocol = st.tabs(
    ["🔍 Detection", "📊 Resultats du projet", "📖 Protocole"]
)

# =========================================================== TAB 1 : DETECTION
with tab_detect:
    if not bundle.has_baseline:
        st.warning(
            "**Aucun classifieur charge.** Place `hand_rf.pkl` (ou `hand_svm.pkl` + `scaler.pkl`) "
            "et `thresholds.json` dans `app/model/`.\n\n"
            "Ces fichiers s'obtiennent en executant `notebooks/08_export_models.ipynb` sur Kaggle "
            "puis en decompressant `visa_models.zip` dans `app/model/`."
        )

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.subheader("1. Image a analyser")

        samples_dir = bundle.dir / "samples"
        sample_files: list[Path] = []
        if samples_dir.exists():
            sample_files = sorted(
                p for p in samples_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )

        picked_sample = None
        if sample_files:
            choice = st.selectbox(
                "Exemple du jeu de test (optionnel)",
                options=["— aucune, je televerse une image —"] + [str(p.relative_to(samples_dir)) for p in sample_files],
            )
            if not choice.startswith("—"):
                picked_sample = samples_dir / choice

        uploaded = st.file_uploader(
            "ou televerser une photo (jpg / png)",
            type=["jpg", "jpeg", "png", "webp"],
        )

        raw = None
        if uploaded is not None:
            raw = uploaded.getvalue()
        elif picked_sample is not None:
            raw = picked_sample.read_bytes()

        if raw is not None:
            img_show = np.asarray(Image.open(__import__("io").BytesIO(raw)).convert("RGB"))
            st.image(img_show, caption="Image d'entree", width="stretch")

    with right:
        st.subheader("2. Verdict")

        if raw is None:
            st.info("Televerse une image (ou choisis un exemple) pour lancer l'analyse.")
        elif not bundle.has_baseline:
            st.error("Classifieur indisponible : impossible de calculer un score.")
        else:
            feats = compute_features(raw)
            st.caption(f"Vecteur de descripteurs : **{feats.shape[0]} dimensions**")

            try:
                score, thr = bundle.score(method, feats)
            except Exception as exc:
                st.error(str(exc))
                score = thr = None

            if score is not None:
                is_anom = score >= thr
                norm = score if method == "rf" else sigmoid(score)
                norm_thr = thr if method == "rf" else sigmoid(thr)

                if is_anom:
                    st.error("### ⚠️ ANOMALIE detectee")
                else:
                    st.success("### ✅ Piece conforme (normale)")

                c1, c2, c3 = st.columns(3)
                c1.metric("Score", f"{score:.3f}")
                c2.metric("Seuil (val, max F1)", f"{thr:.3f}")
                c3.metric("Marge", f"{score - thr:+.3f}")

                st.progress(float(np.clip(norm, 0, 1)), text=f"Score normalise : {norm:.3f}")

                st.caption(
                    "Random Forest : probabilite d'anomalie (0 a 1). "
                    "SVM : marge signee (decision_function), normalisee par sigmoide pour l'affichage. "
                    "Le seuil a ete choisi sur la validation en maximisant le F1."
                )

                # ---------------- localisation
                st.subheader("3. Localisation du defaut")
                if not show_heat:
                    st.caption("Carte desactivee dans la barre laterale.")
                elif not bundle.has_unet:
                    st.info(
                        "Carte indisponible : `unet_resnet34.pt` (et `segmentation_models_pytorch`) "
                        "non charges. La detection reste valide sans localisation."
                    )
                else:
                    img256 = load_img_from_bytes(raw, SIZE)
                    prob = bundle.heatmap(img256)
                    if prob is None:
                        st.info("Le U-Net n'a pas pu produire de carte.")
                    else:
                        peak = float(prob.max())
                        pct = float((prob >= 0.5).mean() * 100)
                        m1, m2 = st.columns(2)
                        m1.metric("Probabilite maximale", f"{peak:.3f}")
                        m2.metric("Surface predite > 0,5", f"{pct:.2f} %")

                        img_show_rgb = np.asarray(
                            Image.open(__import__("io").BytesIO(raw)).convert("RGB")
                        )
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.image(img_show_rgb, caption="Original", width="stretch")
                        with col_b:
                            st.image(
                                overlay_heatmap(img_show_rgb, prob),
                                caption="Carte du defaut (U-Net)",
                                width="stretch",
                            )

                        st.caption(
                            "Rappel du rapport : IoU 0,086 sur le test, et un IoU environ 8x plus "
                            "eleve sur les grands defauts que sur les petits — la localisation est "
                            "fiable surtout quand le defaut est visible apres redimensionnement."
                        )

# =========================================================== TAB 2 : RESULTATS
with tab_results:
    st.subheader("Classement final sur l'ensemble de test")
    st.caption("1 624 images dont 180 anomalies · seuil choisi sur validation · IC 95 % par bootstrap")

    df = load_final_table()
    if df is None:
        st.info("`results/final_table.csv` introuvable — lances le notebook 06 pour le regenerer.")
    else:
        best = df["auroc"].idxmax()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Meilleur AUROC", f"{df['auroc'].max():.3f}", best)
        c2.metric("Meilleur PR-AUC", f"{df['pr_auc'].max():.3f}", df["pr_auc"].idxmax())
        c3.metric("Meilleur F1", f"{df['f1'].max():.3f}", df["f1"].idxmax())
        c4.metric("Methodes comparees", f"{len(df)}")

        show = df.sort_values("auroc", ascending=False)[
            [c for c in ["auroc", "pr_auc", "f1", "precision", "recall", "auroc_CI95"] if c in df.columns]
        ].copy()

        st.dataframe(
            show.style.format(
                {k: "{:.3f}" for k in ["auroc", "pr_auc", "f1", "precision", "recall"] if k in show.columns}
            ),
            width="stretch",
        )
        st.caption(
            "Valeurs de `results/final_table.csv` (exécution de référence du dépôt). Le rapport et "
            "les diapositives citent une exécution antérieure : mêmes modèles, écarts ≤ 0,008 "
            "sur les ensembles (variabilité d'ordonnancement), < 0,003 sur les modèles classiques."
        )

        st.divider()
        st.subheader("Figures d'evaluation")
        figures = [
            ("evaluation/roc_pr.png", "Courbes ROC et precision-rappel"),
            ("evaluation/auroc_per_category.png", "AUROC par categorie"),
            ("evaluation/error_examples.png", "Exemples d'erreurs (faux positifs / faux negatifs)"),
            ("segmentation/seg_size_analysis.png", "IoU selon la taille du defaut"),
            ("segmentation/seg_examples.png", "Exemples de segmentation (image / masque / prediction)"),
            ("cbir/cbir_examples.png", "CBIR : requetes et voisins retrouves"),
        ]
        for rel, caption in figures:
            fp = FIG_DIR / rel
            if fp.exists():
                st.image(str(fp), caption=caption, width="stretch")

# =========================================================== TAB 3 : PROTOCOLE
with tab_protocol:
    st.subheader("Protocole experimental")
    st.markdown(
        """
**Decoupage** — une seule fois, stratifie par *(categorie x label)*, 70 / 15 / 15 %,
graine 42, sauvegarde dans `splits.csv` puis recharge par tous les notebooks.

**Controle de fuite** — empreinte MD5 de chaque image : 0 doublon exact,
0 image partagee entre train / validation / test.

**Seuil** — maximise le F1 sur la **validation** uniquement, puis applique au test.

**Test** — 1 624 images dont 180 anomalies, consulte une seule fois.

**Metriques** — AUROC, PR-AUC, F1, precision, rappel, IoU/Dice, precision@k,
et intervalles de confiance a 95 % par bootstrap. L'accuracy est ecartee
(88,9 % de normales la rend trompeuse).

**Resultat principal** — la baseline classique (Random Forest, AUROC 0,959)
devance les approches profondes : les defauts de 0,18 % de la surface sont
perdus lors du redimensionnement a 224/256 px.
        """
    )

st.divider()
st.caption(
    "Projet M2 I2A — UMBB · depot : github.com/Amine2025926/pattern-recognition-project"
)
