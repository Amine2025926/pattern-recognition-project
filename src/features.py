import os
import numpy as np
from skimage.feature import hog, local_binary_pattern
from skimage.color import rgb2gray
from joblib import Parallel, delayed
from .data import load_img
from .utils import CACHE


def cached(name, fn):
    f = os.path.join(CACHE, name + '.npy')
    if os.path.exists(f):
        return np.load(f)
    x = fn(); np.save(f, x); return x


def handcrafted(path, size=256):
    img = load_img(path, size)
    g = rgb2gray(img)
    g128 = np.asarray(__import__('PIL.Image', fromlist=['Image']).fromarray((g * 255).astype(np.uint8)).resize((128, 128)))
    h = hog(g128, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    gi = (g * 255).astype(np.uint8)
    lbp = local_binary_pattern(gi, 8, 1, 'uniform')
    n = size // 4
    lh = []
    for i in range(4):
        for j in range(4):
            blk = lbp[i * n:(i + 1) * n, j * n:(j + 1) * n]
            lh.append(np.histogram(blk, bins=10, range=(0, 10))[0] / blk.size)
    ch = [np.histogram(img[..., c], bins=16, range=(0, 255))[0] / img[..., c].size for c in range(3)]
    st = np.r_[img.reshape(-1, 3).mean(0), img.reshape(-1, 3).std(0)] / 255
    return np.concatenate([h, *lh, *ch, st]).astype(np.float32)


def handcrafted_all(paths, n_jobs=-1):
    return np.stack(Parallel(n_jobs=n_jobs)(delayed(handcrafted)(p) for p in paths))


def resnet_embeddings(paths, size=224, bs=64):
    import torch, torchvision
    from torch.utils.data import Dataset, DataLoader
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = torch.nn.Identity(); m = m.to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    class D(Dataset):
        def __len__(self): return len(paths)
        def __getitem__(self, i):
            return torch.from_numpy(load_img(paths[i], size)).permute(2, 0, 1)

    out = []
    with torch.no_grad():
        for x in DataLoader(D(), batch_size=bs, num_workers=2):
            x = (x.float() / 255 - mean) / std
            out.append(m(x.to(dev)).cpu().numpy())
    return np.concatenate(out).astype(np.float32)
