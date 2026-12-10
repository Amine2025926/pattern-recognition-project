import os, hashlib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from .utils import WORK, SEED

CATS = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'macaroni1',
        'macaroni2', 'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum']
IMG_EXT = ('.jpg', '.jpeg', '.png')
ANOM = ('anomaly', 'abnormal', 'bad')
NORM = ('normal', 'good')


def get_root():
    if os.path.isdir('/kaggle/input'):
        for d in sorted(os.listdir('/kaggle/input')):
            if 'visa' in d.lower():
                return os.path.join('/kaggle/input', d)
    import kagglehub
    return kagglehub.dataset_download('aminebelhadi12/visa-dataset')


def build_index(root):
    rows, masks, skipped = [], {}, []
    for dp, _, fn in os.walk(root):
        for f in fn:
            if not f.lower().endswith(IMG_EXT):
                continue
            p = os.path.join(dp, f)
            parts = [x.lower() for x in os.path.relpath(p, root).split(os.sep)]
            cat = next((x for x in parts if x in CATS), None)
            stem = os.path.splitext(f)[0]
            if cat is None:
                skipped.append(p); continue
            if 'masks' in parts or 'mask' in parts:
                masks[(cat, stem)] = p; continue
            if any(x in ANOM for x in parts):
                lab = 1
            elif any(x in NORM for x in parts):
                lab = 0
            else:
                skipped.append(p); continue
            rows.append(dict(path=p, category=cat, label=lab, stem=stem))
    df = pd.DataFrame(rows).sort_values('path').reset_index(drop=True)
    df['mask'] = [masks.get((c, s)) if l == 1 else None
                  for c, s, l in zip(df.category, df.stem, df.label)]
    print(f'{len(df)} images indexees | {len(masks)} masks | {len(skipped)} ignorees')
    if skipped:
        print('exemples ignorees:', skipped[:3])
    return df


def make_split(df, seed=SEED, fp=None):
    """Split stratifie (categorie x label) 70/15/15, cree UNE SEULE FOIS puis recharge."""
    fp = fp or os.path.join(WORK, 'splits.csv')
    if os.path.exists(fp):
        s = pd.read_csv(fp)
        return df.merge(s[['path_rel', 'split']], on='path_rel')
    key = df.category + '_' + df.label.astype(str)
    tr, rest = train_test_split(df.index, test_size=0.30, stratify=key, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=key[rest], random_state=seed)
    df = df.copy(); df['split'] = ''
    df.loc[tr, 'split'] = 'train'; df.loc[va, 'split'] = 'val'; df.loc[te, 'split'] = 'test'
    df[['path_rel', 'category', 'label', 'split']].to_csv(fp, index=False)
    return df


def add_rel(df, root):
    df = df.copy()
    df['path_rel'] = [os.path.relpath(p, root) for p in df.path]
    return df


def load_split(root=None):
    root = root or get_root()
    df = add_rel(build_index(root), root)
    return make_split(df)


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def check_leakage(df):
    df = df.copy(); df['md5'] = [md5(p) for p in df.path]
    g = df.groupby('md5').split.nunique()
    dup = g[g > 1]
    print(f'Doublons exacts: {(df.md5.duplicated()).sum()} | hash presents dans >1 split: {len(dup)}')
    return df


def load_img(path, size=256):
    im = Image.open(path)
    if path.lower().endswith(('.jpg', '.jpeg')):
        im.draft('RGB', (size * 2, size * 2))
    return np.asarray(im.convert('RGB').resize((size, size), Image.BILINEAR))
