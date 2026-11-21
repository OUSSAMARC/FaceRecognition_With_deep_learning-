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
CROP_BOX = (32, 75, 145, 188)  # (33, 76, 145, 188)


# =============================================================================
# Attributs et sélection
# =============================================================================
def load_celeba_attrs(path="list_attr_celeba.txt"):
    """Charge le fichier d'attributs CelebA.

    Parameters
    ----------
    path : str, default "list_attr_celeba.txt"
        Chemin de ``list_attr_celeba.txt``.

    Returns
    -------
    pd.DataFrame, shape (202599, 40)
        Index : nom de fichier (ex. ``"000001.jpg"``). Colonnes : les 40 attributs, valeurs 1 (présent)
        ou -1 (absent). Attention, ``No_Beard == -1`` signifie « barbe présente ».
    """
    return pd.read_csv(path, sep=r"\s+", skiprows=1)


# =============================================================================
# Lecture / prétraitement des images
# =============================================================================
def find_best_crop():
    """Cherche le carré de CelebA qui correspond le mieux au cadrage des images db.

    Essaie toutes les tailles de 80 à 160 px et toutes les positions dans le visage moyen CelebA,
    réduit chaque carré en 56x56 (filtre ``area``) et garde celui dont l'écart absolu moyen
    avec le visage moyen db est le plus faible. Affiche le résultat et la carte de différence.

    Returns
    -------
    tuple of int
        Meilleure boîte ``(gauche, haut, droite, bas)`` dans l'image CelebA 178x218.

    Notes
    -----
    Lit ``mean_db.npy`` (56, 56, 3) et ``mean_celeba.npy`` (218, 178, 3) dans le dossier courant.
    """
    db = torch.tensor(np.load("mean_db.npy"), dtype=torch.float32).permute(
        2, 0, 1
    )  # (3, 56, 56)
    cel = torch.tensor(np.load("mean_celeba.npy"), dtype=torch.float32).permute(
        2, 0, 1
    )  # (3, 218, 178)
    Hc, Wc = cel.shape[1:]

    res = []  # (écart, s, x, y)
    for s in range(80, 161):
        for y in range(0, Hc - s + 1):
            crops = torch.stack(
                [cel[:, y : y + s, x : x + s] for x in range(0, Wc - s + 1)]
            )
            small = F.interpolate(
                crops, size=(H, W), mode="area"
            )  # = filtre BOX (moyenne par bloc)
            err = (small - db).abs().mean((1, 2, 3))  # écart absolu moyen (0-255)
            e, x = err.min(0)
            res.append((e.item(), s, x.item(), y))

    res.sort()

    e, s, x, y = res[0]
    BEST_BOX = (x, y, x + s, y + s)
    best = F.interpolate(cel[None, :, y : y + s, x : x + s], size=(H, W), mode="area")[
        0
    ]

    fig, ax = plt.subplots(1, 3, figsize=(10, 3.6))
    ax[0].imshow(db.permute(1, 2, 0).byte())
    ax[0].set_title("moyenne db")
    ax[1].imshow(best.permute(1, 2, 0).byte())
    ax[1].set_title(f"CelebA, box {BEST_BOX}")
    ax[2].imshow((best - db).abs().mean(0), cmap="magma")
    ax[2].set_title(f"|différence|, écart {e:.2f}")
    for a in ax:
        a.axis("off")
    plt.show()
    return BEST_BOX


def load_celeba_images(zip_path, filenames, crop_box=CROP_BOX, size=H, log_every=10000):
    """Lit des images CelebA dans le zip et les met au format des images db.

    Parameters
    ----------
    zip_path : str
        Chemin de ``img_align_celeba.zip``.
    filenames : list of str
        Noms des fichiers à lire (ex. ``"000001.jpg"``), sans le dossier ``img_align_celeba/``.
    crop_box : tuple of int, default CROP_BOX
        Boîte ``(gauche, haut, droite, bas)`` découpée dans l'image 178x218.
    size : int, default 56
        Taille de sortie (carrée).
    log_every : int, default 10000
        Affiche la progression toutes les ``log_every`` images ; 0 ou None : aucun affichage.

    Returns
    -------
    np.ndarray, shape (N, size, size, 3), dtype uint8
        Images recadrées puis redimensionnées (interpolation NEAREST).
    """
    out = np.empty((len(filenames), size, size, C), dtype=np.uint8)
    t0 = time.time()
    with zipfile.ZipFile(zip_path) as zf:
        for i, fn in enumerate(filenames):
            with Image.open(io.BytesIO(zf.read(ZIP_DIR + fn))) as im:
                # il apparait que le crop est plus précis avec NEAREST qu'avec BILINEAR
                out[i] = np.asarray(
                    im.convert("RGB")
                    .crop(crop_box)
                    .resize((size, size), Image.Resampling.NEAREST)
                )
            if log_every and (i + 1) % log_every == 0:
                print(f"  {i + 1}/{len(filenames)} images ({time.time() - t0:.0f}s)")
    return out


def save_raw(X, path, names=None):
    """Sauvegarde des images au même format que ``db_train.raw``.

    Parameters
    ----------
    X : np.ndarray, shape (N, H, W, C)
        Images, converties en uint8 et écrites à la suite (HWC).
    path : str
        Fichier ``.raw`` de sortie.
    names : list of str, optional
        Noms associés aux images, écrits un par ligne dans un ``.txt`` de même nom que ``path``.

    Returns
    -------
    None
    """
    np.ascontiguousarray(X, dtype=np.uint8).tofile(path)
    if names is not None:
        with open(path.rsplit(".", 1)[0] + ".txt", "w") as f:
            f.write("\n".join(names))
    print(f"sauvegardé : {path} ({len(X)} images)")


def load_raw(path, names=True):
    """Relit un fichier ``.raw`` d'images 56x56x3 et, si demandé, ses noms associés.

    Parameters
    ----------
    path : str
        Fichier ``.raw`` (uint8 HWC concaténés).
    names : bool, default True
        Si True, relit aussi le ``.txt`` de même nom écrit par :func:`save_raw`.

    Returns
    -------
    X : np.ndarray, shape (N, 56, 56, 3), dtype uint8
        Images. Seule valeur renvoyée si ``names=False``.
    names : list of str or None
        Noms des images, ou ``None`` si le ``.txt`` n'existe pas. Renvoyé seulement si ``names=True``.
    """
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
    """Calcule une signature compacte de chaque image, pour la recherche de doublons.

    Parameters
    ----------
    X : np.ndarray, shape (N, H, W, 3), dtype uint8
        Images HWC.
    device : torch.device
        Device de calcul.
    bs : int, default 8192
        Nombre d'images traitées à la fois.

    Returns
    -------
    torch.Tensor, shape (N, 196)
        Image en niveaux de gris réduite à 14x14, centrée (moyenne retirée) et de norme 1 :
        insensible à un changement global de luminosité ou de contraste.
    """
    feats = []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(np.ascontiguousarray(X[i : i + bs])).to(device).float()
        g = (x * torch.tensor([0.299, 0.587, 0.114], device=device)).sum(
            -1, keepdim=True
        )  # (B, H, W, 1)
        g = F.adaptive_avg_pool2d(g.permute(0, 3, 1, 2), 14).flatten(1)
        g = g - g.mean(1, keepdim=True)
        feats.append(F.normalize(g, dim=1))
    return torch.cat(feats)


@torch.no_grad()
def nearest_distance(X_new, X_ref, bs=4096):
    """Trouve, pour chaque image de ``X_new``, l'image la plus proche dans ``X_ref``.

    Parameters
    ----------
    X_new : np.ndarray, shape (N, H, W, 3), dtype uint8
        Images à apparier.
    X_ref : np.ndarray, shape (M, H, W, 3), dtype uint8
        Images de référence.
    bs : int, default 4096
        Nombre d'images de ``X_new`` comparées à la fois (mémoire GPU : ``bs x M`` flottants).

    Returns
    -------
    dist : np.ndarray, shape (N,)
        Distance cosinus (``1 - similarité``) entre signatures, 0 = identiques.
    idx : np.ndarray of int, shape (N,)
        Indice dans ``X_ref`` de l'image la plus proche.

    See Also
    --------
    _signature : signature utilisée pour la comparaison.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = _signature(X_ref, device)
    new = _signature(X_new, device)
    dist, idx = [], []
    for i in range(0, len(new), bs):
        sim = new[i : i + bs] @ ref.T
        s, j = sim.max(1)
        dist.append((1 - s).cpu())
        idx.append(j.cpu())
    return torch.cat(dist).numpy(), torch.cat(idx).numpy()


# =============================================================================
# Affichage des correspondances
# =============================================================================
def show_matches(
    match,
    X_db,
    X_celeba,
    celeba_names,
    set_name="train",
    pix_min=20,
    pix_max=50,
    n=10,
    seed=0,
):
    """Affiche des paires (image db, voisin CelebA) dont l'écart pixel est dans une plage donnée.

    Parameters
    ----------
    match : pd.DataFrame
        Sortie de la cellule de matching, colonnes ``set``, ``idx``, ``celeba``, ``pix``.
    X_db : np.ndarray, shape (N, 56, 56, 3)
        ``X_train`` ou ``X_test``, selon ``set_name``.
    X_celeba : np.ndarray, shape (M, 56, 56, 3)
        Images CelebA au format db, dans l'ordre de ``celeba_names``.
    celeba_names : array-like of str
        Noms des fichiers CelebA (ex. ``attrs.index.to_numpy()``).
    set_name : {"train", "test"}, default "train"
        Partie de db à afficher.
    pix_min : float, default 20
        Écart pixel minimal (strict).
    pix_max : float, default 50
        Écart pixel maximal (strict).
    n : int, default 10
        Nombre de paires affichées, tirées au hasard puis triées par écart croissant.
    seed : int, default 0
        Graine du tirage.

    Returns
    -------
    None
    """
    sub = match[(match.set == set_name) & (match.pix < pix_max) & (match.pix > pix_min)]
    print(f"{set_name} : {len(sub)} correspondances avec pix > {pix_min}")
    if len(sub) == 0:
        return
    sub = sub.sample(min(n, len(sub)), random_state=seed).sort_values("pix")
    pos = pd.Index(celeba_names).get_indexer(
        sub.celeba
    )  # nom CelebA -> position dans X_celeba

    fig, ax = plt.subplots(2, len(sub), figsize=(2 * len(sub), 4.6), squeeze=False)
    for k, (r, p) in enumerate(zip(sub.itertuples(), pos)):
        ax[0, k].imshow(X_db[r.idx])
        ax[0, k].set_title(f"{set_name} #{r.idx}", fontsize=8)
        ax[1, k].imshow(X_celeba[p])
        ax[1, k].set_title(f"{r.celeba}\npix = {r.pix:.1f}", fontsize=8)
    for a in ax.flat:
        a.axis("off")
    fig.suptitle(
        f"{set_name} : correspondances avec pix > {pix_min} (haut : db, bas : CelebA)"
    )
    plt.tight_layout()
    plt.show()
