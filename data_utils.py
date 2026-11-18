"""Préparation des données : split numpy -> tenseurs, prétraitement par batch.

Classification binaire d'images uint8 HWC (56x56x3).
"""
from types import SimpleNamespace

import numpy as np
import torch


def make_data(X_tr, y_tr, X_val, y_val, seed=0, on_gpu=True, n_stats=5000):
    """Convertit le split numpy (N, H, W, C) uint8 en tenseurs uint8 NCHW.

    Les tenseurs restent en uint8 (sur GPU si dispo, ~1 Go) : conversion float,
    normalisation et resize sont faits par batch. Calcule aussi les stats de
    normalisation du dataset (sur `n_stats` images du train) et les poids de classe.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    store = device if (amp and on_gpu) else torch.device("cpu")

    def to_tensor(X):
        return torch.from_numpy(np.ascontiguousarray(X)).permute(0, 3, 1, 2).contiguous().to(store)

    Xtr = to_tensor(X_tr)
    torch.manual_seed(seed)
    sub = Xtr[torch.randperm(len(Xtr), device=store)[:n_stats]].float().div_(255)
    stats = (sub.mean((0, 2, 3)).tolist(), sub.std((0, 2, 3)).tolist())
    del sub

    y_tr = np.asarray(y_tr)
    counts = np.bincount(y_tr, minlength=2)
    data = SimpleNamespace(
        device=device, amp=amp, store=store, seed=seed,
        Xtr=Xtr, ytr=torch.from_numpy(y_tr).long().to(store),
        Xval=to_tensor(X_val), y_val=np.asarray(y_val),
        stats=stats,                                          # (mean, std) du dataset, dans [0, 1]
        class_w=torch.tensor(len(y_tr) / (2 * counts), dtype=torch.float32, device=device),
    )
    print(f"device {device}{' ' + torch.cuda.get_device_name(0) if amp else ''} | "
          f"train {len(Xtr)} | val {len(data.Xval)} | classes train {counts.tolist()}")
    return data


def prep(xb, data, augment=False):
    """uint8 NCHW -> float [0, 1] sur le device ; augmentation = 8 symétries du carré."""
    x = xb.to(data.device, non_blocking=True).float().div_(255)
    if augment:
        for tf in (lambda t: t.flip(3), lambda t: t.flip(2), lambda t: t.transpose(2, 3)):
            m = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < 0.5
            x = torch.where(m, tf(x), x)
    return x.contiguous(memory_format=torch.channels_last)


# --- Équilibrage du training set par undersampling ---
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