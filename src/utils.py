import os, random
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             precision_score, recall_score, precision_recall_curve)

SEED = 42
WORK = '/kaggle/working' if os.path.isdir('/kaggle/working') else os.path.abspath('./work')
CACHE = os.path.join(WORK, 'cache')
RES = os.path.join(WORK, 'results')
for d in (WORK, CACHE, RES):
    os.makedirs(d, exist_ok=True)


def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def best_thr(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / (p + r + 1e-12)
    i = np.nanargmax(f[:-1])
    return t[i]


def metrics(y, s, thr):
    pred = (s >= thr).astype(int)
    return dict(auroc=roc_auc_score(y, s), pr_auc=average_precision_score(y, s),
                f1=f1_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), thr=float(thr))


def report(name, df, score):
    """df: DataFrame du split (aligne avec score). Seuil choisi sur VAL, evaluation sur TEST."""
    score = np.asarray(score, dtype=float)
    val = (df.split == 'val').values
    te = (df.split == 'test').values
    thr = best_thr(df.label.values[val], score[val])
    m = metrics(df.label.values[te], score[te], thr)
    m['val_auroc'] = roc_auc_score(df.label.values[val], score[val])
    out = df[['path', 'category', 'label', 'split']].copy()
    out['score'] = score
    out['thr'] = thr
    out.to_csv(os.path.join(RES, f'preds_{name}.csv'), index=False)
    print(f'[{name}] TEST  AUROC={m["auroc"]:.3f}  PR-AUC={m["pr_auc"]:.3f}  F1={m["f1"]:.3f}  '
          f'P={m["precision"]:.3f}  R={m["recall"]:.3f}   (val AUROC={m["val_auroc"]:.3f})')
    return m
