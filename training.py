import gc
import math
import time

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from data_utils import prep, make_train_loader


@torch.no_grad()
def predict(model, X, data, bs=512):
    """Calcule la probabilité de la classe 1 pour chaque image.

    Parameters
    ----------
    model : torch.nn.Module
        Modèle (``Wrapped``) déjà sur ``data.device`` ; passé en mode eval.
    X : torch.Tensor, shape (N, C, H, W), dtype uint8
        Images à prédire (ex. ``data.Xval``).
    data : SimpleNamespace
        Sortie de :func:`data_utils.make_data` (utilise ``device`` et ``amp``).
    bs : int, default 512
        Taille des tranches envoyées au modèle.

    Returns
    -------
    np.ndarray, shape (N,)
        Probabilité softmax de la classe 1.
    """
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        with torch.autocast(data.device.type, enabled=data.amp):
            logits = model(prep(X[i : i + bs], data))
        out.append(logits.float().softmax(1)[:, 1].cpu())
    return torch.cat(out).numpy()


def compute_metrics(y, p, thr=0.5):
    """Calcule les métriques de classification binaire.

    Parameters
    ----------
    y : array-like of int, shape (N,)
        Labels vrais (0 ou 1).
    p : np.ndarray, shape (N,)
        Probabilités prédites de la classe 1.
    thr : float, default 0.5
        Seuil de décision : classe 1 si ``p >= thr``.

    Returns
    -------
    dict
        ``acc``, ``bal_acc``, ``f1`` (classe 1), ``auc`` (calculée sur ``p``, indépendante du seuil),
        ``tpr`` (rappel de la classe 1) et ``tnr`` (rappel de la classe 0).
    """
    pred = (p >= thr).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    return {
        "acc": accuracy_score(y, pred),
        "bal_acc": balanced_accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "auc": roc_auc_score(y, p),
        "tpr": tp / (tp + fn) if (tp + fn) > 0 else 0,
        "tnr": tn / (tn + fp) if (tn + fp) > 0 else 0,
    }


def ckpt_path(name, save_dir="."):
    """Construit le chemin du meilleur checkpoint d'un modèle.

    Parameters
    ----------
    name : str
        Nom du modèle (ex. ``"ResNet18 (ImageNet)"``).
    save_dir : str, default "."
        Dossier de sauvegarde.

    Returns
    -------
    str
        ``<save_dir>/best_<nom>.pt``, les caractères non alphanumériques du nom remplacés par ``_``.
    """
    return (
        f"{save_dir}/best_" + "".join(c if c.isalnum() else "_" for c in name) + ".pt"
    )


class FocalLoss(nn.Module):
    """Focal loss multi-classes (Lin et al., 2017).

    Parameters
    ----------
    gamma : float, default 2.0
        Exposant du facteur ``(1 - p_t)^gamma`` qui atténue les exemples faciles.
        0 : cross-entropy classique.
    weight : torch.Tensor, shape (n_classes,), optional
        Poids ``alpha`` par classe (ex. ``data.class_w``). ``None`` : pas de pondération.
    """

    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma, self.weight = gamma, weight

    def forward(self, logits, target):
        """Calcule la focal loss moyenne du batch.

        Parameters
        ----------
        logits : torch.Tensor, shape (B, n_classes)
            Sorties du modèle.
        target : torch.Tensor, shape (B,), dtype int64
            Labels vrais.

        Returns
        -------
        torch.Tensor
            Loss scalaire (moyenne pondérée par ``weight`` si fourni, comme ``nn.CrossEntropyLoss``).
        """
        logp_t = F.log_softmax(logits.float(), dim=1).gather(1, target[:, None]).squeeze(1)
        loss = -((1 - logp_t.exp()) ** self.gamma) * logp_t
        if self.weight is None:
            return loss.mean()
        w = self.weight[target]
        return (w * loss).sum() / w.sum()


def train_model(
    name,
    build,
    data,
    lr,
    batch=256,
    epochs=15,
    patience=None,
    wd=0.05,
    warmup=0.1,
    smoothing=0.0,
    clip=None,
    augment=False,
    aug_classes=None,
    class_weights=False,
    focal_gamma=None,
    weighted_sampler=False,
    num_workers=8,
    monitor="bal_acc",
    save_dir=".",
    save_weights=False,
):
    """Entraîne un modèle, le valide à chaque epoch et garde le meilleur checkpoint.

    Parameters
    ----------
    name : str
        Nom du modèle (affichage et nom du checkpoint).
    build : callable
        Fonction sans argument qui renvoie un nouveau modèle (``Wrapped``).
    data : SimpleNamespace
        Sortie de :func:`data_utils.make_data`.
    lr : float
        Learning rate maximal (atteint à la fin du warmup).
    batch : int, default 256
        Taille des batchs.
    epochs : int, default 15
        Nombre maximal d'epochs.
    patience : int, optional
        Early stopping : arrêt après ``patience`` epochs sans amélioration de ``monitor``.
        ``None`` : pas d'early stopping.
    wd : float, default 0.05
        Weight decay d'AdamW (non appliqué aux biais, normalisations et embeddings ViT).
    warmup : float, default 0.1
        Fraction des steps en warmup linéaire, suivie d'une décroissance cosine.
    smoothing : float, default 0.0
        Label smoothing de la cross-entropy.
    clip : float, optional
        Norme maximale des gradients. ``None`` : pas de clipping.
    augment : bool, default False
        Applique ``data.train_transform`` aux images du train.
    aug_classes : iterable of int, optional
        Labels à augmenter (ex. ``[0]``). ``None`` : toutes les classes.
    class_weights : bool, default False
        Pondère la cross-entropy par ``data.class_w``.
    focal_gamma : float, optional
        Si fourni, utilise une focal loss de paramètre ``focal_gamma`` au lieu de la cross-entropy
        (``class_weights`` sert alors de poids alpha ; ``smoothing`` est ignoré). ``None`` : cross-entropy.
    weighted_sampler : bool, default False
        Utilise un ``WeightedRandomSampler`` (batchs équilibrés en moyenne).
        À ne pas combiner avec ``class_weights`` (double correction).
    num_workers : int, default 8
        Nombre de workers du DataLoader.
    monitor : str, default "bal_acc"
        Métrique de validation (clé de :func:`compute_metrics`) qui définit le meilleur checkpoint.
    save_dir : str, default "."
        Dossier du checkpoint.
    save_weights : bool, default False
        Si True, écrit le meilleur checkpoint sur disque (voir :func:`ckpt_path`).

    Returns
    -------
    dict
        - ``metrics`` : métriques de validation du meilleur checkpoint
        - ``p_val`` : probabilités de validation du meilleur checkpoint
        - ``epoch`` : epoch du meilleur checkpoint
        - ``file`` : chemin du checkpoint, ou ``None``
        - ``hist`` : ``pd.DataFrame`` des métriques par epoch
        - ``params`` : nombre de paramètres
        - ``time`` : durée totale en secondes

    Notes
    -----
    - Optimiseur AdamW, mixed precision sur GPU.
    - Les workers du DataLoader sont arrêtés même en cas d'erreur ou d'interruption.
    - Le modèle et ses poids sont supprimés de la RAM / VRAM à la fin ; seuls les résultats sont renvoyés.
    """
    torch.manual_seed(data.seed)
    model = build().to(data.device).to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== {name} | {n_params / 1e6:.1f} M params | lr {lr} | batch {batch} ===")

    decay, no_decay = [], []
    for pname, p in model.named_parameters():
        skip = p.ndim <= 1 or any(
            k in pname for k in ("pos_emb", "cls_token", "class_token")
        )
        (no_decay if skip else decay).append(p)
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": wd},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )

    gc.collect()  # détruit les anciens loaders AVANT le fork des workers
    loader = make_train_loader(
        data,
        batch,
        augment=augment,
        aug_classes=aug_classes,
        weighted_sampler=weighted_sampler,
        seed=data.seed,
        num_workers=num_workers,
    )
    steps = len(loader)  # = len(Xtr) // batch (drop_last)
    total, warm = epochs * steps, max(1, int(warmup * epochs * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / warm
            if s < warm
            else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
        ),
    )
    weight = data.class_w if class_weights else None
    if focal_gamma is not None:
        crit = FocalLoss(gamma=focal_gamma, weight=weight)
    else:
        crit = nn.CrossEntropyLoss(weight=weight, label_smoothing=smoothing)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=data.amp)
        if hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=data.amp)
    )

    hist, best, bad, t_start = [], None, 0, time.time()
    try:
        for ep in range(1, epochs + 1):
            model.train()
            t0, tot = time.time(), torch.zeros((), device=data.device)
            for xb, yb in loader:
                with torch.autocast(data.device.type, enabled=data.amp):
                    loss = crit(
                        model(prep(xb, data)), yb.to(data.device, non_blocking=True)
                    )
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                if clip:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += loss.detach()

            p_val = predict(model, data.Xval, data)
            m = compute_metrics(data.y_val, p_val)
            hist.append({"epoch": ep, "train_loss": (tot / steps).item(), **m})
            improved = best is None or m[monitor] > best["metrics"][monitor]
            print(
                f"  ep {ep:2d} | loss {hist[-1]['train_loss']:.4f} | "
                + " ".join(f"{k} {v:.4f}" for k, v in m.items())
                + f" | {time.time() - t0:.0f}s {'*' if improved else ''}"
            )
            if improved:
                bad = 0
                best = {
                    "metrics": m,
                    "p_val": p_val,
                    "epoch": ep,
                    "state": {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    },
                }
            else:
                bad += 1
                if patience and bad >= patience:
                    print(
                        f"  early stopping (pas d'amélioration de {monitor} depuis {patience} epochs)"
                    )
                    break
    finally:
        shutdown_loader(loader)  # arrête les workers, même après Ctrl+C ou une erreur

    # --- sauvegarde (optionnelle) des poids, puis libération RAM / VRAM ---
    state = best.pop("state")
    if save_weights:
        best["file"] = ckpt_path(name, save_dir)
        torch.save(state, best["file"])
        print(f"  poids sauvegardés : {best['file']}")
    else:
        best["file"] = None
    elapsed = time.time() - t_start
    # toutes les références aux paramètres (modèle, optimiseur, listes de params, dernière loss)
    # doivent disparaître pour que la mémoire soit réellement rendue
    del model, opt, sched, scaler, crit, state, decay, no_decay, p, loss, loader
    free_memory()
    return {**best, "hist": pd.DataFrame(hist), "params": n_params, "time": elapsed}


def shutdown_loader(loader):
    """Arrête les workers (persistants) d'un DataLoader.

    Parameters
    ----------
    loader : torch.utils.data.DataLoader
        Loader dont les workers doivent être arrêtés. Sans effet s'il n'a pas de workers actifs.

    Returns
    -------
    None

    Notes
    -----
    Un loader arrêté ne tente plus rien dans son ``__del__`` : s'il est hérité par les workers
    d'un futur DataLoader (fork), il n'y provoque plus d'erreur.
    ``_iterator`` et ``_shutdown_workers`` sont internes à PyTorch (stables, mais pas officiels).
    """
    it = getattr(loader, "_iterator", None)
    if it is not None and hasattr(it, "_shutdown_workers"):
        it._shutdown_workers()


def free_memory():
    """Libère la mémoire inutilisée.

    Lance le garbage collector Python puis, si un GPU est disponible, rend au GPU
    la mémoire CUDA gardée en cache par PyTorch.

    Returns
    -------
    None
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train_all(models, data, **common_kw):
    """Entraîne successivement plusieurs modèles.

    Parameters
    ----------
    models : dict
        ``{nom: (build, kw)}`` : ``build`` renvoie un nouveau modèle, ``kw`` est un dict
        d'arguments propres à ce modèle pour :func:`train_model`.
    data : SimpleNamespace
        Sortie de :func:`data_utils.make_data`.
    **common_kw
        Arguments de :func:`train_model` communs à tous les modèles.
        En cas de conflit, ``kw`` (propre au modèle) est prioritaire.

    Returns
    -------
    dict
        ``{nom: résultat de train_model}``.
    """
    return {
        name: train_model(name, build, data, **{**common_kw, **kw})
        for name, (build, kw) in models.items()
    }
