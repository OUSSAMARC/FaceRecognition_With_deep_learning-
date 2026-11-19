"""Préparation des images CelebA pour enrichir le training set.

Constat (appariement de db_train.raw avec CelebA, 99,9 % des images retrouvées) :
la règle  Eyeglasses == 1 | Wearing_Hat == 1 | Mustache == 1  reproduit le label 0
à 99,99 % sur le train. La barbe seule (No_Beard == -1) n'en fait PAS partie :
~11 300 visages barbus sans moustache sont labellisés 1.

Les images sont lues directement dans img_align_celeba.zip (178x218, alignées),
croppées sur le visage puis réduites à 56x56 avec le même cadrage que db_train.raw.
"""
import io
import time
import zipfile

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

H, W, C = 56, 56, 3
ZIP_DIR = "img_align_celeba/"
# (gauche, haut, droite, bas) dans l'image 178x218. Calibré en alignant le visage moyen CelebA
# sur celui de db_train.raw : carré de 112 px = exactement 2x56 (le dataset semble issu de CelebA).
CROP_BOX = (33, 53, 145, 165)


# =============================================================================
# Attributs et sélection
# =============================================================================
def load_celeba_attrs(path="list_attr_celeba.txt"):
    """DataFrame (index = nom de fichier, 40 colonnes d'attributs à valeurs ±1)."""
    return pd.read_csv(path, sep=r"\s+", skiprows=1)


def class0_mask(attrs):
    """Règle classe 0 : lunettes OU chapeau OU barbe."""
    return (attrs.Eyeglasses == 1) | (attrs.Wearing_Hat == 1) | (attrs.No_Beard == -1)


def select_class0(attrs, drop_blurry=True):
    """Noms des fichiers CelebA candidats pour la classe 0."""
    m = class0_mask(attrs)
    if drop_blurry:
        m &= attrs.Blurry != 1
    print(f"CelebA classe 0 : {m.sum()} images "
          f"(lunettes {(attrs.Eyeglasses[m] == 1).sum()}, chapeau {(attrs.Wearing_Hat[m] == 1).sum()}, "
          f"barbe {(attrs.No_Beard[m] == -1).sum()} ; une image peut cumuler)")
    return attrs.index[m].tolist()


def select_no_attr(attrs, n=None, seed=0, drop_blurry=True):
    """Visages CelebA SANS lunettes / chapeau / barbe / moustache / goatee.

    Sert au test anti-raccourci de source : ces images ne doivent pas être prédites en classe 0.
    """
    m = ~class0_mask(attrs) & (attrs.Mustache != 1) & (attrs.Goatee != 1)
    if drop_blurry:
        m &= attrs.Blurry != 1
    names = attrs.index[m].to_numpy()
    if n is not None:
        names = np.random.default_rng(seed).choice(names, n, replace=False)
    return list(names)


# =============================================================================
# Lecture / prétraitement des images
# =============================================================================
def load_celeba_images(zip_path, filenames, crop_box=CROP_BOX, size=H, log_every=10000):
    """Lit les JPG dans le zip, crop sur le visage, réduit à size x size. Renvoie uint8 (N, size, size, 3)."""
    out = np.empty((len(filenames), size, size, C), dtype=np.uint8)
    t0 = time.time()
    with zipfile.ZipFile(zip_path) as zf:
        for i, fn in enumerate(filenames):
            with Image.open(io.BytesIO(zf.read(ZIP_DIR + fn))) as im:
                out[i] = np.asarray(im.convert("RGB").crop(crop_box).resize((size, size), Image.BOX))
            if log_every and (i + 1) % log_every == 0:
                print(f"  {i + 1}/{len(filenames)} images ({time.time() - t0:.0f}s)")
    return out


def save_raw(X, path, names=None):
    """Sauvegarde au même format que db_train.raw (uint8 HWC concaténés) + noms dans un .txt."""
    np.ascontiguousarray(X, dtype=np.uint8).tofile(path)
    if names is not None:
        with open(path.rsplit(".", 1)[0] + ".txt", "w") as f:
            f.write("\n".join(names))
    print(f"sauvegardé : {path} ({len(X)} images)")


def load_raw(path, names=True):
    """Relit un .raw (N, 56, 56, 3) et, si dispo, la liste de noms associée."""
    X = np.fromfile(path, dtype=np.uint8).reshape(-1, H, W, C)
    if not names:
        return X
    try:
        with open(path.rsplit(".", 1)[0] + ".txt") as f:
            return X, f.read().split("\n")
    except FileNotFoundError:
        return X, None


# =============================================================================
# Dédoublonnage
# =============================================================================
def _signature(X, device, bs=8192):
    """Signature d'image : niveaux de gris 14x14, centrée et normalisée (insensible à la luminosité)."""
    feats = []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(device).float()
        g = (x * torch.tensor([0.299, 0.587, 0.114], device=device)).sum(-1, keepdim=True)  # (B, H, W, 1)
        g = F.adaptive_avg_pool2d(g.permute(0, 3, 1, 2), 14).flatten(1)
        g = g - g.mean(1, keepdim=True)
        feats.append(F.normalize(g, dim=1))
    return torch.cat(feats)


@torch.no_grad()
def nearest_distance(X_new, X_ref, bs=4096):
    """Pour chaque image de X_new : distance (cosinus, 0 = identique) à l'image la plus proche de X_ref, et son indice."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = _signature(X_ref, device)
    new = _signature(X_new, device)
    dist, idx = [], []
    for i in range(0, len(new), bs):
        sim = new[i:i + bs] @ ref.T
        s, j = sim.max(1)
        dist.append((1 - s).cpu())
        idx.append(j.cpu())
    return torch.cat(dist).numpy(), torch.cat(idx).numpy()
