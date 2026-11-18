"""Utilitaires d'entraînement partagés CNN / ViT.

Classification binaire d'images uint8 HWC (56x56x3). Usage depuis le notebook :
    from train_utils import make_data, train_model, show_results, ...
"""
import math
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)

IMAGENET_STATS = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


# =============================================================================
# Données
# =============================================================================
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


# =============================================================================
# Modèles
# =============================================================================
class Wrapped(nn.Module):
    """Normalisation + resize intégrés au modèle (propres à chaque modèle, sauvegardés avec ses poids)."""

    def __init__(self, net, stats, size=None):
        super().__init__()
        self.net, self.size = net, size
        self.register_buffer("mean", torch.tensor(stats[0]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(stats[1]).view(1, 3, 1, 1))

    def forward(self, x):                       # x : float dans [0, 1]
        x = (x - self.mean) / self.std
        if self.size and x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return self.net(x)


def tv_pretrained(name, n_classes=2):
    """Modèle torchvision pré-entraîné ImageNet (CNN ou ViT), tête remplacée."""
    try:
        m = getattr(tvm, name)(weights="DEFAULT")
    except Exception as e:
        print(f"  ! poids ImageNet indisponibles pour {name} ({type(e).__name__}) -> init aléatoire")
        m = getattr(tvm, name)(weights=None)
    if hasattr(m, "fc"):                                   # ResNet
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif hasattr(m, "heads"):                              # ViT
        m.heads.head = nn.Linear(m.heads.head.in_features, n_classes)
    elif isinstance(m.classifier, nn.Linear):              # DenseNet
        m.classifier = nn.Linear(m.classifier.in_features, n_classes)
    else:                                                  # EfficientNet, MobileNet, ConvNeXt
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    return m


class SimpleCNN(nn.Module):
    """Baseline from scratch : 4 blocs (conv-BN-ReLU) x2 + maxpool."""

    def __init__(self, n_classes=2):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def resnet18_small(n_classes=2):
    """ResNet18 from scratch, stem adapté aux petites images (pas de downsampling initial)."""
    m = tvm.resnet18(weights=None, num_classes=n_classes)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m


# =============================================================================
# Prétraitement, prédiction, métriques
# =============================================================================
def prep(xb, data, augment=False):
    """uint8 NCHW -> float [0, 1] sur le device ; augmentation = 8 symétries du carré."""
    x = xb.to(data.device, non_blocking=True).float().div_(255)
    if augment:
        for tf in (lambda t: t.flip(3), lambda t: t.flip(2), lambda t: t.transpose(2, 3)):
            m = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < 0.5
            x = torch.where(m, tf(x), x)
    return x.contiguous(memory_format=torch.channels_last)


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
    return {"acc": accuracy_score(y, pred),
            "bal_acc": balanced_accuracy_score(y, pred),
            "f1": f1_score(y, pred, zero_division=0),
            "auc": roc_auc_score(y, p)}


# =============================================================================
# Entraînement
# =============================================================================
def train_model(name, build, data, lr, batch=256, epochs=15, patience=4, wd=0.05,
                warmup=0.1, smoothing=0.0, clip=None, augment=True, class_weights=True,
                monitor="auc", save_dir="."):
    """Entraîne build() (un Wrapped), valide à chaque epoch, garde et sauvegarde le meilleur checkpoint.

    - AdamW, sans weight decay sur biais / normalisations / embeddings ViT
    - warmup linéaire (fraction `warmup` des steps) puis décroissance cosine
    - mixed precision sur GPU, early stopping sur `monitor`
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

    n = len(data.Xtr)
    steps = n // batch                      # drop_last (évite un batch de 1 avec BatchNorm)
    total, warm = epochs * steps, max(1, int(warmup * epochs * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    crit = nn.CrossEntropyLoss(weight=data.class_w if class_weights else None, label_smoothing=smoothing)
    scaler = (torch.amp.GradScaler("cuda", enabled=data.amp) if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=data.amp))

    hist, best, bad, t_start = [], None, 0, time.time()
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot = time.time(), torch.zeros((), device=data.device)
        perm = torch.randperm(n, device=data.store)
        for s in range(steps):
            b = perm[s * batch:(s + 1) * batch]
            with torch.autocast(data.device.type, enabled=data.amp):
                loss = crit(model(prep(data.Xtr[b], data, augment)), data.ytr[b].to(data.device))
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
            if bad >= patience:
                print(f"  early stopping (pas d'amélioration de {monitor} depuis {patience} epochs)")
                break

    best["file"] = f"{save_dir}/best_" + "".join(c if c.isalnum() else "_" for c in name) + ".pt"
    torch.save(best.pop("state"), best["file"])
    del model, opt
    if data.amp:
        torch.cuda.empty_cache()
    return {**best, "hist": pd.DataFrame(hist), "params": n_params, "time": time.time() - t_start}


def train_all(models, data, **common_kw):
    """models : {nom: (build, kw)}. common_kw s'applique à tous, kw propre au modèle prioritaire."""
    return {name: train_model(name, build, data, **{**common_kw, **kw}) for name, (build, kw) in models.items()}


# =============================================================================
# Affichage
# =============================================================================
def show_results(results, data, monitor="auc"):
    """Tableau récapitulatif + loss / métrique val / ROC + matrices de confusion (seuil 0.5)."""
    from IPython.display import display

    df = pd.DataFrame([{"modèle": k, **v["metrics"], "best_epoch": v["epoch"],
                        "params (M)": v["params"] / 1e6, "temps (min)": v["time"] / 60}
                       for k, v in results.items()]).set_index("modèle").sort_values(monitor, ascending=False)
    display(df.round(4))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for name, r in results.items():
        axes[0].plot(r["hist"]["epoch"], r["hist"]["train_loss"], marker=".", label=name)
        axes[1].plot(r["hist"]["epoch"], r["hist"][monitor], marker=".", label=name)
        fpr, tpr, _ = roc_curve(data.y_val, r["p_val"])
        axes[2].plot(fpr, tpr, label=f"{name} (AUC {r['metrics']['auc']:.3f})")
    axes[2].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(title="Train loss", xlabel="epoch")
    axes[1].set(title=f"Validation {monitor}", xlabel="epoch")
    axes[2].set(title="ROC (validation, meilleur checkpoint)", xlabel="FPR", ylabel="TPR")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    plt.tight_layout()
    plt.show()

    fig, axes = plt.subplots(1, len(results), figsize=(3.2 * len(results), 3.4), squeeze=False)
    for ax, (name, r) in zip(axes[0], results.items()):
        cm = confusion_matrix(data.y_val, (r["p_val"] >= 0.5).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
        ax.set(xlabel="prédit", ylabel="vrai", xticks=[0, 1], yticks=[0, 1])
        ax.set_title(name, fontsize=8)
    plt.tight_layout()
    plt.show()
