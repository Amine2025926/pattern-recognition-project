"""Descripteurs de la baseline — reproduction EXACTE du notebook 02.

    HOG    : 1 764 dims  (orientations=9, pixels_per_cell=(16,16), cells_per_block=(2,2), sur 128x128)
    LBP    :   160 dims  (grille 4x4, 10 bins, uniform, P=8 R=1)
    Couleur:    48 dims  (3 canaux x 16 bins)
    Stats  :     6 dims  (moyenne + ecart-type RGB, divises par 255)
    ------------------------------------------------
    Total  : 1 978 dims

Toute modification ici doit rester alignee avec le notebook 02, sinon les
modeles exportes ne sont plus valides.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import hog, local_binary_pattern

SIZE = 256
N_FEATURES = 1978

# Compatibilite Pillow 9/10/11/12
try:
    _BILINEAR = Image.Resampling.BILINEAR
    _NEAREST = Image.Resampling.NEAREST
except AttributeError:  # pragma: no cover - anciennes versions
    _BILINEAR = Image.BILINEAR
    _NEAREST = Image.NEAREST


def load_img_from_bytes(data: bytes, size: int = SIZE) -> np.ndarray:
    """Charge une image envoyee par l'utilisateur (upload) et la redimensionne."""
    im = Image.open(io.BytesIO(data))
    return np.asarray(im.convert("RGB").resize((size, size), _BILINEAR))


def load_img(path: str | Path, size: int = SIZE) -> np.ndarray:
    """Identique au notebook 02 (avec l'optimisation `draft` pour les JPEG)."""
    path = str(path)
    im = Image.open(path)
    if path.lower().endswith((".jpg", ".jpeg")):
        try:
            im.draft("RGB", (size * 2, size * 2))
        except Exception:
            pass
    return np.asarray(im.convert("RGB").resize((size, size), _BILINEAR))


def handcrafted_from_array(img: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Calcule le vecteur de 1 978 dimensions a partir d'une image deja a `size`x`size`."""
    img = np.asarray(img)
    if img.shape[0] != size or img.shape[1] != size:
        img = np.asarray(Image.fromarray(img).resize((size, size), _BILINEAR))

    g = rgb2gray(img)

    # --- HOG sur une version 128x128 en niveaux de gris ---
    g128 = np.asarray(
        Image.fromarray((g * 255).astype(np.uint8)).resize((128, 128))
    )
    h = hog(
        g128,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
    )

    # --- LBP : histogramme par bloc 4x4 ---
    gi = (g * 255).astype(np.uint8)
    lbp = local_binary_pattern(gi, 8, 1, "uniform")
    n = size // 4
    lh = []
    for i in range(4):
        for j in range(4):
            blk = lbp[i * n:(i + 1) * n, j * n:(j + 1) * n]
            lh.append(np.histogram(blk, bins=10, range=(0, 10))[0] / blk.size)

    # --- Histogrammes couleur + statistiques ---
    ch = [
        np.histogram(img[..., c], bins=16, range=(0, 255))[0] / img[..., c].size
        for c in range(3)
    ]
    st = np.r_[img.reshape(-1, 3).mean(0), img.reshape(-1, 3).std(0)] / 255

    vec = np.concatenate([h, *lh, *ch, st]).astype(np.float32)
    assert vec.shape[0] == N_FEATURES, f"dimension inattendue: {vec.shape[0]}"
    return vec


def handcrafted(path: str | Path, size: int = SIZE) -> np.ndarray:
    return handcrafted_from_array(load_img(path, size), size)


def handcrafted_bytes(data: bytes, size: int = SIZE) -> np.ndarray:
    return handcrafted_from_array(load_img_from_bytes(data, size), size)


if __name__ == "__main__":
    # Auto-test rapide : image aleatoire -> (1978,)
    rng = np.random.default_rng(42)
    dummy = rng.integers(0, 255, (SIZE, SIZE, 3), dtype=np.uint8)
    v = handcrafted_from_array(dummy)
    print("shape:", v.shape, "| dtype:", v.dtype, "| min/max:", float(v.min()), float(v.max()))
