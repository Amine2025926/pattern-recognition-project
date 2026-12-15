"""Chargement des artefacts exportes par le notebook 08 + calcul des scores.

Artefacts attendus dans `app/model/` :

    hand_rf.pkl        Random Forest (baseline, 500 arbres)
    hand_svm.pkl       SVM RBF (baseline, C=10)
    scaler.pkl         StandardScaler associe au SVM
    unet_resnet34.pt   poids du U-Net (segmentation_models_pytorch)
    thresholds.json    seuils choisis sur la validation (max F1)
    samples/           (optionnel) quelques images d'exemple

Si un artefact manque, l'objet reste utilisable : les methodes concernees sont
simplement signalees comme indisponibles (pas de plantage).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "model"

# Preprocessing ImageNet du U-Net (identique au notebook 05)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_REQUIRED = {
    "hand_rf.pkl": "Random Forest (baseline)",
    "hand_svm.pkl": "SVM RBF (baseline)",
    "scaler.pkl": "StandardScaler du SVM",
    "thresholds.json": "seuils de decision",
}


class ModelBundle:
    """Charge tout ce qui est disponible et expose des scores unitaires."""

    def __init__(self, model_dir: str | Path = MODEL_DIR) -> None:
        self.dir = Path(model_dir)
        self.rf = None
        self.svm = None
        self.scaler = None
        self.thresholds: dict = {}
        self.unet = None
        self.device = "cpu"
        self.errors: list[str] = []
        self._load()

    # ------------------------------------------------------------------ load
    def _load(self) -> None:
        th = self.dir / "thresholds.json"
        if th.exists():
            try:
                self.thresholds = json.loads(th.read_text(encoding="utf-8"))
            except Exception as exc:  # pragma: no cover
                self.errors.append(f"thresholds.json illisible : {exc}")
        else:
            self.errors.append("thresholds.json manquant")

        try:
            import joblib

            rf = self.dir / "hand_rf.pkl"
            if rf.exists():
                self.rf = joblib.load(rf)
            else:
                self.errors.append("hand_rf.pkl manquant")

            svm = self.dir / "hand_svm.pkl"
            sc = self.dir / "scaler.pkl"
            if svm.exists() and sc.exists():
                self.svm = joblib.load(svm)
                self.scaler = joblib.load(sc)
            else:
                self.errors.append("hand_svm.pkl / scaler.pkl manquant(s)")
        except Exception as exc:  # pragma: no cover
            self.errors.append(f"chargement des modeles sklearn impossible : {exc}")

        pt = self.dir / "unet_resnet34.pt"
        if pt.exists():
            try:
                import torch
                import segmentation_models_pytorch as smp

                net = smp.Unet(
                    "resnet34", encoder_weights=None, in_channels=3, classes=1
                )
                state = torch.load(pt, map_location="cpu")
                net.load_state_dict(state)
                net.eval()
                self.unet = net
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                self.unet.to(self.device)
            except ModuleNotFoundError:
                self.errors.append(
                    "unet_resnet34.pt present mais segmentation_models_pytorch n'est pas installe"
                )
            except Exception as exc:  # pragma: no cover
                self.errors.append(f"chargement du U-Net impossible : {exc}")

    # -------------------------------------------------------------- status
    @property
    def has_baseline(self) -> bool:
        return self.rf is not None or self.svm is not None

    @property
    def has_unet(self) -> bool:
        return self.unet is not None

    def status(self) -> dict:
        return {
            "dossier": str(self.dir),
            "random_forest": self.rf is not None,
            "svm": self.svm is not None and self.scaler is not None,
            "unet": self.has_unet,
            "seuils": self.thresholds,
            "erreurs": self.errors,
            "fichiers_attendus": list(_REQUIRED.keys()),
        }

    # --------------------------------------------------------------- scores
    def score(self, method: str, feats: np.ndarray) -> tuple[float, float]:
        """Retourne (score, seuil). `method` vaut 'rf' ou 'svm'."""
        feats = np.asarray(feats, dtype=np.float32).reshape(1, -1)

        if method == "rf":
            if self.rf is None:
                raise RuntimeError("Random Forest indisponible (hand_rf.pkl manquant)")
            s = float(self.rf.predict_proba(feats)[0, 1])
            thr = float(self.thresholds.get("hand_rf", 0.5))
            return s, thr

        if method == "svm":
            if self.svm is None or self.scaler is None:
                raise RuntimeError("SVM indisponible (hand_svm.pkl / scaler.pkl manquant)")
            z = self.scaler.transform(feats)
            s = float(self.svm.decision_function(z)[0])
            thr = float(self.thresholds.get("hand_svm", 0.0))
            return s, thr

        raise ValueError(f"methode inconnue : {method}")

    # ------------------------------------------------------------ heatmap
    def heatmap(self, img256: np.ndarray) -> np.ndarray | None:
        """Carte de probabilite du defaut (HxW, valeurs 0..1), ou None."""
        if self.unet is None:
            return None
        import torch

        x = ((np.asarray(img256, dtype=np.float32) / 255.0 - _MEAN) / _STD)
        x = np.transpose(x, (2, 0, 1))[None, ...]
        with torch.no_grad():
            logits = self.unet(torch.from_numpy(x).to(self.device))
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
        return prob


if __name__ == "__main__":
    import pprint

    pprint.pprint(ModelBundle().status())
