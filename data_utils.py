"""Préparation des données : Dataset / DataLoader (augmentation par image sur CPU), prétraitement par batch.

Classification binaire d'images uint8 HWC (56x56x3).
Les images restent en RAM côté CPU ; seuls les batchs sont envoyés sur le GPU.
"""
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler, WeightedRandomSampler
from torchvision.transforms import v2


# =============================================================================
# Dataset / DataLoader
# =============================================================================
class ImageDataset(Dataset):
    """Images uint8 (N, H, W, C) en numpy (ou memmap) -> (tenseur uint8 CHW, label), transform par image."""

    def __init__(self, X, y, transform=None, aug_classes=None):
        self.X, self.y, self.transform = X, np.asarray(y, dtype=np.int64), transform
        self.aug_classes = None if aug_classes is None else set(aug_classes)   # None = toutes les classes

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = torch.from_numpy(np.ascontiguousarray(self.X[i])).permute(2, 0, 1)   # uint8 CHW
        y = self.y[i]
        if self.transform is not None and (self.aug_classes is None or y in self.aug_classes):
            x = self.transform(x)
        return x, y


def make_train_loader(data, batch, augment=False, aug_classes=None, weighted_sampler=False, seed=0,
                      num_workers=8):
    """DataLoader du training set.

    - augment=True : data.train_transform appliquée à chaque image (dans les workers, sur CPU)
    - aug_classes : labels à augmenter (ex. [0]) ; None = toutes les classes
    - weighted_sampler=False : RandomSampler (chaque image vue une fois par epoch, ordre aléatoire)
    - weighted_sampler=True  : WeightedRandomSampler, tirage AVEC remise, probabilité d'une image
      ∝ 1 / effectif de sa classe -> batchs équilibrés en moyenne ; une epoch = len(Xtr) tirages
    drop_last=True : évite un dernier batch de 1 image (BatchNorm).
    """
    g = torch.Generator().manual_seed(seed)
    ds = ImageDataset(data.Xtr, data.ytr, data.train_transform if augment else None, aug_classes)
    if weighted_sampler:
        w = data.class_w.cpu().double()[torch.from_numpy(data.ytr)]   # class_w = n / (2 * effectif)
        sampler = WeightedRandomSampler(w, num_samples=len(ds), replacement=True, generator=g)
    else:
        sampler = RandomSampler(ds, generator=g)
    return DataLoader(ds, batch_size=batch, sampler=sampler, drop_last=True,
                      num_workers=num_workers, pin_memory=data.device.type == "cuda",
                      persistent_workers=num_workers > 0, generator=g)


# =============================================================================
# Préparation des données
# =============================================================================
def make_data(X_tr, y_tr, X_val, y_val, seed=0, n_stats=5000, train_transform=None):
    """Regroupe les données et les infos communes à tous les modèles.

    - X_tr reste un tableau numpy (N, H, W, C) uint8 sur CPU : lu image par image par le DataLoader
    - X_val est converti en tenseur uint8 NCHW sur CPU (évalué par tranches dans predict)
    - stats de normalisation du dataset (sur n_stats images du train) et poids de classe
    - train_transform : augmentation utilisée quand augment=True (par défaut default_augment())
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    sub = np.asarray(X_tr[np.sort(rng.choice(len(X_tr), min(n_stats, len(X_tr)), replace=False))],
                     dtype=np.float32) / 255
    stats = (sub.mean((0, 1, 2)).tolist(), sub.std((0, 1, 2)).tolist())
    del sub

    y_tr = np.asarray(y_tr, dtype=np.int64)
    counts = np.bincount(y_tr, minlength=2)
    data = SimpleNamespace(
        device=device, amp=device.type == "cuda", store=torch.device("cpu"), seed=seed,
        Xtr=X_tr, ytr=y_tr,
        Xval=torch.from_numpy(np.ascontiguousarray(X_val)).permute(0, 3, 1, 2).contiguous(),
        y_val=np.asarray(y_val),
        stats=stats,                                          # (mean, std) du dataset, dans [0, 1]
        class_w=torch.tensor(len(y_tr) / (2 * counts), dtype=torch.float32, device=device),
        train_transform=train_transform,
    )
    print(f"device {device}{' ' + torch.cuda.get_device_name(0) if data.amp else ''} | "
          f"train {len(X_tr)} | val {len(data.Xval)} | classes train {counts.tolist()}")
    return data


def prep(xb, data):
    """Batch uint8 NCHW (CPU ou GPU) -> float [0, 1] sur le device, format channels_last."""
    x = xb.to(data.device, non_blocking=True).float().div_(255)
    return x.contiguous(memory_format=torch.channels_last)


# =============================================================================
# Équilibrage du training set par undersampling
# =============================================================================
def balance_tr_val_set_by_undersampling(X_tr, y_tr, title="", seed = 0):
    """Équilibrage du training set par undersampling de la classe majoritaire.
    """
    rng = np.random.default_rng(seed)

    # Indices des deux classes dans le training set
    idx_0 = np.flatnonzero(y_tr == 0)
    idx_1 = np.flatnonzero(y_tr == 1)

    # Nombre d'images de la classe minoritaire
    n_samples = len(idx_0)

    # Sélection aléatoire de n_samples images de la classe 1
    idx_1_sampled = rng.choice(
        idx_1,
        size=n_samples,
        replace=False
    )

    # Combiner les indices des deux classes
    idx_balanced = np.concatenate([idx_0, idx_1_sampled])

    # Mélanger les indices
    rng.shuffle(idx_balanced)

    # Nouveau training set équilibré
    X_tr = X_tr[idx_balanced]
    y_tr = y_tr[idx_balanced]

    # Vérification
    print(f"{title} set équilibré : {len(X_tr)} images")

    for lbl in np.unique(y_tr):
        n = np.sum(y_tr == lbl)
        print(f"Label {lbl}: {n} images ({100*n/len(y_tr):.1f} %)")
    return X_tr, y_tr
