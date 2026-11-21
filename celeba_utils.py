import io
import time
import zipfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image

H, W, C = 56, 56, 3
ZIP_DIR = "img_align_celeba/"
# (gauche, haut, droite, bas) dans l'image 178x218. Calibré en alignant le visage moyen CelebA
# sur celui de db_train.raw : carré de 112 px = exactement 2x56 (le dataset semble issu de CelebA).
CROP_BOX = (32, 75, 145, 188) # (33, 76, 145, 188)


# =============================================================================
# Attributs et sélection
# =============================================================================
def load_celeba_attrs(path="list_attr_celeba.txt"):
    """DataFrame (index = nom de fichier, 40 colonnes d'attributs à valeurs ±1)."""
    return pd.read_csv(path, sep=r"\s+", skiprows=1)


# =============================================================================
# Lecture / prétraitement des images
# =============================================================================
def find_best_crop():
    "Recherche du crop optimal de CelebA pour correspondre à la moyenne db_train.raw"
    db  = torch.tensor(np.load("mean_db.npy"),     dtype=torch.float32).permute(2, 0, 1)   # (3, 56, 56)
    cel = torch.tensor(np.load("mean_celeba.npy"), dtype=torch.float32).permute(2, 0, 1)   # (3, 218, 178)
    Hc, Wc = cel.shape[1:]

    res = []                                                 # (écart, s, x, y)
    for s in range(80, 161):
        for y in range(0, Hc - s + 1):
            crops = torch.stack([cel[:, y:y + s, x:x + s] for x in range(0, Wc - s + 1)])
            small = F.interpolate(crops, size=(H, W), mode="area")      # = filtre BOX (moyenne par bloc)
            err = (small - db).abs().mean((1, 2, 3))                     # écart absolu moyen (0-255)
            e, x = err.min(0)
            res.append((e.item(), s, x.item(), y))

    res.sort()

    e, s, x, y = res[0]
    BEST_BOX = (x, y, x + s, y + s)
    best = F.interpolate(cel[None, :, y:y + s, x:x + s], size=(H, W), mode="area")[0]

    fig, ax = plt.subplots(1, 3, figsize=(10, 3.6))
    ax[0].imshow(db.permute(1, 2, 0).byte());   ax[0].set_title("moyenne db")
    ax[1].imshow(best.permute(1, 2, 0).byte()); ax[1].set_title(f"CelebA, box {BEST_BOX}")
    ax[2].imshow((best - db).abs().mean(0), cmap="magma"); ax[2].set_title(f"|différence|, écart {e:.2f}")
    for a in ax: a.axis("off")
    plt.show()
    return BEST_BOX

def load_celeba_images(zip_path, filenames, crop_box=CROP_BOX, size=H, log_every=10000):
    """Lit les JPG dans le zip, crop sur le visage, réduit à size x size. Renvoie uint8 (N, size, size, 3)."""
    out = np.empty((len(filenames), size, size, C), dtype=np.uint8)
    t0 = time.time()
    with zipfile.ZipFile(zip_path) as zf:
        for i, fn in enumerate(filenames):
            with Image.open(io.BytesIO(zf.read(ZIP_DIR + fn))) as im:
                # il apparait que le crop est plus précis avec NEAREST qu'avec BILINEAR
                out[i] = np.asarray(im.convert("RGB").crop(crop_box).resize((size, size), Image.Resampling.NEAREST))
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

# =============================================================================
# Affichage des correspondances
# =============================================================================
def show_matches(match, X_db, X_celeba, celeba_names, set_name="train", pix_min=20, pix_max = 50, n=10, seed=0):
    """Affiche n paires (image db, voisin CelebA) du set choisi dont l'écart pixel est > pix_min.

    match        : DataFrame (colonnes set, idx, celeba, pix), sortie de la cellule de matching
    X_db         : X_train ou X_test, selon set_name
    X_celeba     : images CelebA 56x56 (N, 56, 56, 3), dans l'ordre de celeba_names
    celeba_names : noms des fichiers CelebA (ex. attrs.index.to_numpy())
    """
    sub = match[(match.set == set_name) & (match.pix < pix_max) & (match.pix > pix_min)]
    print(f"{set_name} : {len(sub)} correspondances avec pix > {pix_min}")
    if len(sub) == 0:
        return
    sub = sub.sample(min(n, len(sub)), random_state=seed).sort_values("pix")
    pos = pd.Index(celeba_names).get_indexer(sub.celeba)       # nom CelebA -> position dans X_celeba

    fig, ax = plt.subplots(2, len(sub), figsize=(2 * len(sub), 4.6), squeeze=False)
    for k, (r, p) in enumerate(zip(sub.itertuples(), pos)):
        ax[0, k].imshow(X_db[r.idx])
        ax[0, k].set_title(f"{set_name} #{r.idx}", fontsize=8)
        ax[1, k].imshow(X_celeba[p])
        ax[1, k].set_title(f"{r.celeba}\npix = {r.pix:.1f}", fontsize=8)
    for a in ax.flat:
        a.axis("off")
    fig.suptitle(f"{set_name} : correspondances avec pix > {pix_min} (haut : db, bas : CelebA)")
    plt.tight_layout()
    plt.show()