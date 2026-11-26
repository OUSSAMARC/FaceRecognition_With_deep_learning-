import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_curve, confusion_matrix
from training import compute_metrics


def show_results(
    results, data, monitor="bal_acc", csv_filename="results_préliminaire.csv"
):
    """Affiche et sauvegarde le bilan d'un ou plusieurs entraînements.

    Affiche un tableau récapitulatif, les courbes de loss, de la métrique de validation
    et ROC, puis une matrice de confusion par modèle (seuil 0.5).

    Parameters
    ----------
    results : dict
        ``{nom: résultat de training.train_model}`` (sortie de :func:`training.train_all`).
    data : SimpleNamespace
        Sortie de :func:`data_utils.make_data` (utilise ``y_val``).
    monitor : str, default "bal_acc"
        Métrique utilisée pour trier le tableau et tracer la courbe de validation.
    csv_filename : str, default "results_préliminaire.csv"
        Fichier où le tableau récapitulatif (arrondi à 4 décimales) est écrit.

    Returns
    -------
    None
    """
    from IPython.display import display

    df = (
        pd.DataFrame(
            [
                {
                    "modèle": k,
                    **v["metrics"],
                    "best_epoch": v["epoch"],
                    "params (M)": v["params"] / 1e6,
                    "temps (min)": v["time"] / 60,
                }
                for k, v in results.items()
            ]
        )
        .set_index("modèle")
        .sort_values(monitor, ascending=False)
    )
    display(df.round(4))
    df.round(4).to_csv(csv_filename, index=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for name, r in results.items():
        axes[0].plot(
            r["hist"]["epoch"], r["hist"]["train_loss"], marker=".", label=name
        )
        axes[1].plot(r["hist"]["epoch"], r["hist"][monitor], marker=".", label=name)
        fpr, tpr, _ = roc_curve(data.y_val, r["p_val"])
        axes[2].plot(fpr, tpr, label=f"{name} (AUC {r['metrics']['auc']:.3f})")
    axes[2].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(title="Train loss", xlabel="epoch")
    axes[1].set(title=f"Validation {monitor}", xlabel="epoch")
    axes[2].set(
        title="ROC (validation, meilleur checkpoint)", xlabel="FPR", ylabel="TPR"
    )
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    plt.tight_layout()
    plt.show()

    fig, axes = plt.subplots(
        1, len(results), figsize=(3.2 * len(results), 3.4), squeeze=False
    )
    for ax, (name, r) in zip(axes[0], results.items()):
        cm = confusion_matrix(
            data.y_val, (r["p_val"] >= 0.5).astype(int), labels=[0, 1]
        )
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                color="white" if v > cm.max() / 2 else "black",
            )
        ax.set(xlabel="prédit", ylabel="vrai", xticks=[0, 1], yticks=[0, 1])
        ax.set_title(name, fontsize=8)
    plt.tight_layout()
    plt.show()


def grad_cam(model, x, target_class, layer):
    """Calcule les cartes Grad-CAM d'un batch d'images.

    Parameters
    ----------
    model : models.Wrapped
        Modèle en mode eval.
    x : torch.Tensor, shape (B, C, H, W)
        Images float dans [0, 1] (sortie de :func:`data_utils.prep`).
    target_class : int
        Classe dont on explique le score.
    layer : str
        Nom du module de ``model.net`` dont on prend les activations (ex. ``"layer4"`` pour un ResNet).

    Returns
    -------
    cams : np.ndarray, shape (B, H, W)
        Cartes Grad-CAM à la résolution de ``x``, normalisées dans [0, 1] image par image.
    probs : np.ndarray, shape (B, n_classes)
        Probabilités softmax du modèle.
    """
    store = {}
    hook = dict(model.net.named_modules())[layer].register_forward_hook(
        lambda mod, inp, out: store.__setitem__("act", out)
    )
    try:
        with torch.enable_grad():
            logits = model(x)
            score = logits[
                :, target_class
            ].sum()  # images indépendantes (BN en eval) -> somme OK
            grads = torch.autograd.grad(score, store["act"])[0]
    finally:
        hook.remove()
    act = store["act"]
    weights = grads.mean(
        (2, 3), keepdim=True
    )  # importance de chaque canal = gradient moyen
    cam = F.relu(
        (weights * act).sum(1, keepdim=True)
    )  # combinaison pondérée des cartes d'activation
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[
        :, 0
    ]
    cam = cam - cam.amin((1, 2), keepdim=True)
    cam = cam / cam.amax((1, 2), keepdim=True).clamp_min(1e-8)
    return cam.detach().cpu().numpy(), logits.float().softmax(1).detach().cpu().numpy()


def viz_mean_images(X_train, y_train):
    """Affiche l'image moyenne de chaque classe (0 et 1).

    Parameters
    ----------
    X_train : np.ndarray, shape (N, H, W, C) or (N, C, H, W)
        Images, en uint8 [0, 255] ou en float [0, 1] (memmap accepté).
    y_train : array-like of int, shape (N,)
        Labels (0 ou 1).

    Returns
    -------
    None
    """
    y_train = np.asarray(y_train)
    mean_images = [
        np.asarray(X_train[y_train == c]).mean(0, dtype=np.float64) for c in range(2)
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    for ax, img, c in zip(axes, mean_images, range(2)):
        if img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):  # CHW -> HWC
            img = img.transpose(1, 2, 0)
        if img.max() > 1:  # [0, 255] -> [0, 1]
            img = img / 255
        ax.imshow(img, vmin=0, vmax=1)
        ax.set(
            title=f"Classe {c} ({(y_train == c).sum()} images)", xticks=[], yticks=[]
        )
    plt.tight_layout()
    plt.show()

def best_threshold(y, p, title="", plot=True):
    """Cherche le seuil de décision qui maximise la balanced accuracy et compare au seuil 0.5.

    Parameters
    ----------
    y : array-like of int, shape (N,)
        Labels vrais (0 ou 1).
    p : np.ndarray, shape (N,)
        Probabilités prédites de la classe 1 (ex. ``results[name]["p_val"]``).
    title : str, default ""
        Titre du graphique et préfixe de l'affichage.
    plot : bool, default True
        Si True, trace bal_acc, TPR et TNR en fonction du seuil.

    Returns
    -------
    best_thr : float
        Seuil qui maximise la balanced accuracy (classe 1 si ``p >= best_thr``).
    metrics : dict
        Métriques de :func:`training.compute_metrics` au seuil ``best_thr``.
    """

    y = np.asarray(y)
    fpr, tpr, thr = roc_curve(y, p)
    fpr, tpr, thr = fpr[1:], tpr[1:], thr[1:]  # thr[0] = inf, ignoré
    tnr = 1 - fpr
    bal = (tpr + tnr) / 2
    i = bal.argmax()
    best_thr = float(thr[i])

    m05, mbest = compute_metrics(y, p, 0.5), compute_metrics(y, p, best_thr)
    fmt = lambda m: " ".join(f"{k} {v:.4f}" for k, v in m.items())
    print(f"{title}\n  seuil 0.5    : {fmt(m05)}\n  seuil {best_thr:.4f} : {fmt(mbest)}")

    if plot:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(thr, bal, label="bal_acc", lw=2)
        ax.plot(thr, tpr, label="TPR (rappel classe 1)", alpha=0.7)
        ax.plot(thr, tnr, label="TNR (rappel classe 0)", alpha=0.7)
        ax.axvline(0.5, ls="--", c="gray", label=f"0.5 : bal_acc {m05['bal_acc']:.4f}")
        ax.axvline(best_thr, c="r", label=f"{best_thr:.4f} : bal_acc {mbest['bal_acc']:.4f}")
        ax.set(xlabel="seuil", ylabel="score", xlim=(0, 1), title=title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.show()
    return best_thr, mbest