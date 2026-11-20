import gc
import math
import time

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix

from data_utils import prep, make_train_loader


@torch.no_grad()
def predict(model, X, data, bs=512):
    """Probabilité de la classe 1 pour chaque image de X."""
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        with torch.autocast(data.device.type, enabled=data.amp):
            logits = model(prep(X[i:i + bs], data))
        out.append(logits.float().softmax(1)[:, 1].cpu())
    return torch.cat(out).numpy()


def compute_metrics(y, p, thr=0.5):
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
    """Chemin du meilleur checkpoint d'un modèle à partir de son nom."""
    return f"{save_dir}/best_" + "".join(c if c.isalnum() else "_" for c in name) + ".pt"


def train_model(name, build, data, lr, batch=256, epochs=15, patience=None, wd=0.05,
                warmup=0.1, smoothing=0.0, clip=None, augment=False, aug_classes=None, class_weights=False,
                weighted_sampler=False, num_workers=8, monitor="bal_acc", save_dir=".", save_weights=False):
    """Entraîne build() (un Wrapped), valide à chaque epoch, garde le meilleur checkpoint.

    - AdamW, sans weight decay sur biais / normalisations / embeddings ViT
    - warmup linéaire (fraction `warmup` des steps) puis décroissance cosine
    - mixed precision sur GPU, early stopping sur `monitor`
    - batchs fournis par un DataLoader (num_workers processus CPU) ; augment=True -> data.train_transform
      appliquée image par image ; weighted_sampler=True -> WeightedRandomSampler (classes équilibrées)
    - save_weights=True : meilleur checkpoint écrit sur disque (best_<nom>.pt), sinon rien n'est écrit
    - dans tous les cas, modèle et poids sont supprimés de la RAM / VRAM à la fin ;
      seuls les résultats (métriques, prédictions val, historique) sont renvoyés
    """
    torch.manual_seed(data.seed)
    model = build().to(data.device).to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== {name} | {n_params / 1e6:.1f} M params | lr {lr} | batch {batch} ===")

    decay, no_decay = [], []
    for pname, p in model.named_parameters():
        skip = p.ndim <= 1 or any(k in pname for k in ("pos_emb", "cls_token", "class_token"))
        (no_decay if skip else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr)

    gc.collect()                            # détruit les anciens loaders AVANT le fork des workers
    loader = make_train_loader(data, batch, augment=augment, aug_classes=aug_classes,
                               weighted_sampler=weighted_sampler,
                               seed=data.seed, num_workers=num_workers)
    steps = len(loader)                     # = len(Xtr) // batch (drop_last)
    total, warm = epochs * steps, max(1, int(warmup * epochs * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    crit = nn.CrossEntropyLoss(weight=data.class_w if class_weights else None, label_smoothing=smoothing)
    scaler = (torch.amp.GradScaler("cuda", enabled=data.amp) if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=data.amp))

    hist, best, bad, t_start = [], None, 0, time.time()
    try:
        for ep in range(1, epochs + 1):
            model.train()
            t0, tot = time.time(), torch.zeros((), device=data.device)
            for xb, yb in loader:
                with torch.autocast(data.device.type, enabled=data.amp):
                    loss = crit(model(prep(xb, data)), yb.to(data.device, non_blocking=True))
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
            print(f"  ep {ep:2d} | loss {hist[-1]['train_loss']:.4f} | "
                  + " ".join(f"{k} {v:.4f}" for k, v in m.items())
                  + f" | {time.time() - t0:.0f}s {'*' if improved else ''}")
            if improved:
                bad = 0
                best = {"metrics": m, "p_val": p_val, "epoch": ep,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            else:
                bad += 1
                if patience and bad >= patience:
                    print(f"  early stopping (pas d'amélioration de {monitor} depuis {patience} epochs)")
                    break
    finally:
        shutdown_loader(loader)             # arrête les workers, même après Ctrl+C ou une erreur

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

    Un loader arrêté ne tente plus rien dans son __del__ : s'il est hérité par les workers
    d'un futur DataLoader (fork), il n'y provoque plus d'erreur.
    `_iterator` / `_shutdown_workers` sont internes à PyTorch (stables, mais pas officiels).
    """
    it = getattr(loader, "_iterator", None)
    if it is not None and hasattr(it, "_shutdown_workers"):
        it._shutdown_workers()


def free_memory():
    """Force le garbage collector et rend au GPU la mémoire CUDA en cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train_all(models, data, **common_kw):
    """models : {nom: (build, kw)}. common_kw s'applique à tous, kw propre au modèle prioritaire."""
    return {name: train_model(name, build, data, **{**common_kw, **kw}) for name, (build, kw) in models.items()}
