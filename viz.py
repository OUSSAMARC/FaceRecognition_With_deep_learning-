import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_curve, confusion_matrix


def show_results(results, data, monitor="bal_acc", csv_filename="results_préliminaire.csv"):
    """Tableau récapitulatif + loss / métrique val / ROC + matrices de confusion (seuil 0.5)."""
    from IPython.display import display

    df = pd.DataFrame([{"modèle": k, **v["metrics"], "best_epoch": v["epoch"],
                        "params (M)": v["params"] / 1e6, "temps (min)": v["time"] / 60}
                       for k, v in results.items()]).set_index("modèle").sort_values(monitor, ascending=False)
    display(df.round(4))
    df.round(4).to_csv(csv_filename, index=True)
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


def grad_cam(model, x, target_class, layer):
    """Carte Grad-CAM (B, H, W) normalisée dans [0, 1], à la résolution de x.

    model : un Wrapped en mode eval ; x : float [0, 1] (sortie de prep) ;
    layer : nom du module dans model.net (ex. "layer4" pour un ResNet).
    Renvoie (cams, probas softmax (B, n_classes)).
    """
    store = {}
    hook = dict(model.net.named_modules())[layer].register_forward_hook(
        lambda mod, inp, out: store.__setitem__("act", out))
    try:
        with torch.enable_grad():
            logits = model(x)
            score = logits[:, target_class].sum()      # images indépendantes (BN en eval) -> somme OK
            grads = torch.autograd.grad(score, store["act"])[0]
    finally:
        hook.remove()
    act = store["act"]
    weights = grads.mean((2, 3), keepdim=True)          # importance de chaque canal = gradient moyen
    cam = F.relu((weights * act).sum(1, keepdim=True))  # combinaison pondérée des cartes d'activation
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam - cam.amin((1, 2), keepdim=True)
    cam = cam / cam.amax((1, 2), keepdim=True).clamp_min(1e-8)
    return cam.detach().cpu().numpy(), logits.float().softmax(1).detach().cpu().numpy()

def viz_mean_images(X_train, y_train):
    """Images moyennes par classe.

    X_train : (N, H, W, C) ou (N, C, H, W), en uint8 [0, 255] ou en float [0, 1].
    """
    y_train = np.asarray(y_train)
    mean_images = [np.asarray(X_train[y_train == c]).mean(0, dtype=np.float64) for c in range(2)]
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    for ax, img, c in zip(axes, mean_images, range(2)):
        if img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):    # CHW -> HWC
            img = img.transpose(1, 2, 0)
        if img.max() > 1:                                              # [0, 255] -> [0, 1]
            img = img / 255
        ax.imshow(img, vmin=0, vmax=1)
        ax.set(title=f"Classe {c} ({(y_train == c).sum()} images)", xticks=[], yticks=[])
    plt.tight_layout()
    plt.show()
