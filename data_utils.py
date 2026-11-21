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
    """Dataset d'images uint8 stockées en numpy, avec augmentation optionnelle par classe.

    Parameters
    ----------
    X : np.ndarray or np.memmap, shape (N, H, W, C), dtype uint8
        Images au format HWC, lues une par une (compatible memmap).
    y : array-like of int, shape (N,)
        Labels des images.
    transform : callable, optional
        Transformation appliquée à un tenseur uint8 (C, H, W) et renvoyant un tenseur
        uint8 de même forme (ex. ``torchvision.transforms.v2.Compose``). ``None`` : aucune.
    aug_classes : iterable of int, optional
        Labels dont les images reçoivent ``transform``. ``None`` : toutes les classes.

    Notes
    -----
    ``__getitem__(i)`` renvoie ``(x, y)`` avec ``x`` un tenseur uint8 (C, H, W) et ``y`` un int64.
    """

    def __init__(self, X, y, transform=None, aug_classes=None):
        self.X, self.y, self.transform = X, np.asarray(y, dtype=np.int64), transform
        self.aug_classes = (
            None if aug_classes is None else set(aug_classes)
        )  # None = toutes les classes

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = torch.from_numpy(np.ascontiguousarray(self.X[i])).permute(
            2, 0, 1
        )  # uint8 CHW
        y = self.y[i]
        if self.transform is not None and (
            self.aug_classes is None or y in self.aug_classes
        ):
            x = self.transform(x)
        return x, y


def make_train_loader(
    data,
    batch,
    augment=False,
    aug_classes=None,
    weighted_sampler=False,
    seed=0,
    num_workers=8,
):
    """Construit le DataLoader du training set.

    Parameters
    ----------
    data : SimpleNamespace
        Sortie de :func:`make_data` (utilise ``Xtr``, ``ytr``, ``train_transform``,
        ``class_w`` et ``device``).
    batch : int
        Taille des batchs.
    augment : bool, default False
        Si True, ``data.train_transform`` est appliquée image par image dans les workers (CPU).
    aug_classes : iterable of int, optional
        Labels à augmenter (ex. ``[0]``). ``None`` : toutes les classes.
    weighted_sampler : bool, default False
        False : ``RandomSampler``, chaque image vue une fois par epoch dans un ordre aléatoire.
        True : ``WeightedRandomSampler``, tirage avec remise, probabilité d'une image
        proportionnelle à 1 / effectif de sa classe (batchs équilibrés en moyenne).
    seed : int, default 0
        Graine du générateur utilisé par le sampler et les workers.
    num_workers : int, default 8
        Nombre de processus CPU qui chargent et augmentent les images.

    Returns
    -------
    torch.utils.data.DataLoader
        Fournit des batchs ``(xb, yb)`` : ``xb`` uint8 (B, C, H, W), ``yb`` int64 (B,).

    Notes
    -----
    - ``drop_last=True`` évite un dernier batch d'une seule image (BatchNorm).
    - Avec ``weighted_sampler=True``, une epoch compte ``len(Xtr)`` tirages.
    - Workers persistants entre epochs ; ``pin_memory`` activé sur GPU.
    """
    g = torch.Generator().manual_seed(seed)
    ds = ImageDataset(
        data.Xtr, data.ytr, data.train_transform if augment else None, aug_classes
    )
    if weighted_sampler:
        w = data.class_w.cpu().double()[
            torch.from_numpy(data.ytr)
        ]  # class_w = n / (2 * effectif)
        sampler = WeightedRandomSampler(
            w, num_samples=len(ds), replacement=True, generator=g
        )
    else:
        sampler = RandomSampler(ds, generator=g)
    return DataLoader(
        ds,
        batch_size=batch,
        sampler=sampler,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=data.device.type == "cuda",
        persistent_workers=num_workers > 0,
        generator=g,
    )


# =============================================================================
# Préparation des données
# =============================================================================
def make_data(X_tr, y_tr, X_val, y_val, seed=0, n_stats=5000, train_transform=None):
    """Regroupe les données et les informations communes à tous les modèles.

    Parameters
    ----------
    X_tr : np.ndarray, shape (N, H, W, C), dtype uint8
        Images d'entraînement, laissées en numpy sur CPU (lues image par image par le DataLoader).
    y_tr : array-like of int, shape (N,)
        Labels d'entraînement (0 ou 1).
    X_val : np.ndarray, shape (M, H, W, C), dtype uint8
        Images de validation.
    y_val : array-like of int, shape (M,)
        Labels de validation.
    seed : int, default 0
        Graine (tirage des images pour les statistiques, sampler, initialisation des modèles).
    n_stats : int, default 5000
        Nombre d'images du train utilisées pour calculer moyenne et écart-type par canal.
    train_transform : callable, optional
        Augmentation utilisée quand ``augment=True`` dans :func:`training.train_model`.
        ``None`` : aucune augmentation, même avec ``augment=True``.

    Returns
    -------
    SimpleNamespace
        Attributs :

        - ``device`` (torch.device), ``amp`` (bool, mixed precision si GPU), ``store`` (CPU), ``seed``
        - ``Xtr`` (numpy, inchangé), ``ytr`` (np.ndarray int64)
        - ``Xval`` (tenseur uint8 (M, C, H, W) sur CPU), ``y_val`` (np.ndarray)
        - ``stats`` : ``(mean, std)`` par canal, dans [0, 1]
        - ``class_w`` : tenseur (2,) ``n / (2 * effectif)`` sur ``device``
        - ``train_transform``
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    sub = (
        np.asarray(
            X_tr[
                np.sort(rng.choice(len(X_tr), min(n_stats, len(X_tr)), replace=False))
            ],
            dtype=np.float32,
        )
        / 255
    )
    stats = (sub.mean((0, 1, 2)).tolist(), sub.std((0, 1, 2)).tolist())
    del sub

    y_tr = np.asarray(y_tr, dtype=np.int64)
    counts = np.bincount(y_tr, minlength=2)
    data = SimpleNamespace(
        device=device,
        amp=device.type == "cuda",
        store=torch.device("cpu"),
        seed=seed,
        Xtr=X_tr,
        ytr=y_tr,
        Xval=torch.from_numpy(np.ascontiguousarray(X_val))
        .permute(0, 3, 1, 2)
        .contiguous(),
        y_val=np.asarray(y_val),
        stats=stats,  # (mean, std) du dataset, dans [0, 1]
        class_w=torch.tensor(
            len(y_tr) / (2 * counts), dtype=torch.float32, device=device
        ),
        train_transform=train_transform,
    )
    print(
        f"device {device}{' ' + torch.cuda.get_device_name(0) if data.amp else ''} | "
        f"train {len(X_tr)} | val {len(data.Xval)} | classes train {counts.tolist()}"
    )
    return data


def prep(xb, data):
    """Prépare un batch pour le modèle.

    Parameters
    ----------
    xb : torch.Tensor, shape (B, C, H, W), dtype uint8
        Batch d'images, sur CPU ou GPU.
    data : SimpleNamespace
        Sortie de :func:`make_data` (utilise ``device``).

    Returns
    -------
    torch.Tensor, shape (B, C, H, W), dtype float32
        Batch sur ``data.device``, valeurs dans [0, 1], format mémoire ``channels_last``.
    """
    x = xb.to(data.device, non_blocking=True).float().div_(255)
    return x.contiguous(memory_format=torch.channels_last)


# =============================================================================
# Équilibrage du training set par undersampling
# =============================================================================
def balance_tr_val_set_by_undersampling(X_tr, y_tr, title="", seed=0):
    """Équilibre le training set par undersampling de la classe 1.

    Parameters
    ----------
    X_tr : np.ndarray, shape (N, H, W, C)
        Images.
    y_tr : np.ndarray of int, shape (N,)
        Labels (0 ou 1).
    title : str, default ""
        Préfixe des messages affichés.
    seed : int, default 0
        Graine du tirage aléatoire.

    Returns
    -------
    X_tr : np.ndarray
        Images équilibrées et mélangées : toutes celles de classe 0, autant de classe 1 tirées au hasard.
    y_tr : np.ndarray
        Labels correspondants.

    Notes
    -----
    Suppose que la classe 0 est la minoritaire (le nombre d'images gardées est l'effectif de la classe 0).
    """
    rng = np.random.default_rng(seed)

    # Indices des deux classes dans le training set
    idx_0 = np.flatnonzero(y_tr == 0)
    idx_1 = np.flatnonzero(y_tr == 1)

    # Nombre d'images de la classe minoritaire
    n_samples = len(idx_0)

    # Sélection aléatoire de n_samples images de la classe 1
    idx_1_sampled = rng.choice(idx_1, size=n_samples, replace=False)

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
