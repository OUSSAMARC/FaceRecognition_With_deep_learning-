"""Modèles : wrapper de normalisation/resize, backbones torchvision pré-entraînés, CNN from scratch."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

IMAGENET_STATS = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
FACENET_STATS = ([0.5] * 3, [128 / 255] * 3)

class Wrapped(nn.Module):
    """Enveloppe un réseau avec sa normalisation et son redimensionnement.

    La normalisation est stockée dans des buffers : elle est sauvegardée avec les poids du modèle.

    Parameters
    ----------
    net : torch.nn.Module
        Réseau de classification.
    stats : tuple of (list of float, list of float)
        ``(mean, std)`` par canal, dans [0, 1] (ex. ``IMAGENET_STATS`` ou ``data.stats``).
    size : int, optional
        Taille (carrée) à laquelle les images sont redimensionnées avant ``net``.
        ``None`` : pas de redimensionnement.
    """

    def __init__(self, net, stats, size=None):
        super().__init__()
        self.net, self.size = net, size
        self.register_buffer("mean", torch.tensor(stats[0]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(stats[1]).view(1, 3, 1, 1))

    def forward(self, x):  # x : float dans [0, 1]
        """Normalise, redimensionne puis applique le réseau.

        Parameters
        ----------
        x : torch.Tensor, shape (B, C, H, W)
            Images float dans [0, 1] (sortie de :func:`data_utils.prep`).

        Returns
        -------
        torch.Tensor, shape (B, n_classes)
            Logits.
        """
        x = (x - self.mean) / self.std
        if self.size and x.shape[-1] != self.size:
            x = F.interpolate(
                x, size=(self.size, self.size), mode="bilinear", align_corners=False
            )
        return self.net(x)


def tv_model(name, pretrained=True, n_classes=2):
    """Crée un modèle torchvision (CNN ou ViT) avec une nouvelle tête de classification.

    Parameters
    ----------
    name : str
        Nom de la fonction ``torchvision.models`` (ex. ``"resnet18"``, ``"convnext_tiny"``, ``"vit_b_16"``).
    pretrained : bool, default True
        True : poids ImageNet (``weights="DEFAULT"``) ; s'ils ne sont pas disponibles,
        un message est affiché et le modèle est initialisé aléatoirement.
        False : initialisation aléatoire.
    n_classes : int, default 2
        Nombre de sorties de la nouvelle tête.

    Returns
    -------
    torch.nn.Module
        Modèle dont la dernière couche linéaire est remplacée par ``nn.Linear(.., n_classes)``.

    Notes
    -----
    Même architecture dans les deux cas : seule l'initialisation des poids change,
    ce qui permet de mesurer l'effet du pré-entraînement.
    """
    if pretrained:
        try:
            m = getattr(tvm, name)(weights="DEFAULT")
        except Exception as e:
            print(
                f"  ! poids ImageNet indisponibles pour {name} ({type(e).__name__}) -> init aléatoire"
            )
            m = getattr(tvm, name)(weights=None)
    else:
        m = getattr(tvm, name)(weights=None)
    if hasattr(m, "fc"):  # ResNet
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif hasattr(m, "heads"):  # ViT
        m.heads.head = nn.Linear(m.heads.head.in_features, n_classes)
    elif isinstance(m.classifier, nn.Linear):  # DenseNet
        m.classifier = nn.Linear(m.classifier.in_features, n_classes)
    else:  # EfficientNet, MobileNet, ConvNeXt, VGG
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    return m


def tv_pretrained(name, n_classes=2):
    """Crée un modèle torchvision pré-entraîné ImageNet, tête remplacée.

    Parameters
    ----------
    name : str
        Nom de la fonction ``torchvision.models``.
    n_classes : int, default 2
        Nombre de sorties de la nouvelle tête.

    Returns
    -------
    torch.nn.Module
        Voir :func:`tv_model`.
    """
    return tv_model(name, pretrained=True, n_classes=n_classes)


def tv_scratch(name, n_classes=2):
    """Crée un modèle torchvision initialisé aléatoirement (entraînement from scratch).

    Parameters
    ----------
    name : str
        Nom de la fonction ``torchvision.models``.
    n_classes : int, default 2
        Nombre de sorties de la nouvelle tête.

    Returns
    -------
    torch.nn.Module
        Voir :func:`tv_model`.
    """
    return tv_model(name, pretrained=False, n_classes=n_classes)


class SimpleCNN(nn.Module):
    """CNN simple entraîné from scratch (baseline).

    4 blocs [(conv 3x3 - BatchNorm - ReLU) x 2 + maxpool 2x2], de 32 à 256 canaux,
    puis global average pooling, dropout 0.3 et couche linéaire.

    Parameters
    ----------
    n_classes : int, default 2
        Nombre de sorties.
    """

    def __init__(self, n_classes=2):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128), block(128, 256)
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        """Applique le réseau.

        Parameters
        ----------
        x : torch.Tensor, shape (B, 3, H, W)
            Images normalisées.

        Returns
        -------
        torch.Tensor, shape (B, n_classes)
            Logits.
        """
        return self.head(self.features(x))


def facenet(n_classes=2, pretrained="vggface2", dropout_prob=0.6):
    """Crée un InceptionResnetV1 (FaceNet) pré-entraîné, avec une nouvelle tête de classification.

    Parameters
    ----------
    n_classes : int, default 2
        Nombre de sorties de la nouvelle tête.
    pretrained : {"vggface2", "casia-webface"} or None, default "vggface2"
        Poids pré-entraînés (téléchargés au premier appel, ~110 Mo). ``None`` : initialisation aléatoire.
    dropout_prob : float, default 0.6
        Dropout avant la couche d'embedding.

    Returns
    -------
    torch.nn.Module
        Modèle qui renvoie des logits (B, n_classes). Entrée attendue : 160x160, normalisée
        avec ``FACENET_STATS`` (à passer à ``Wrapped``).
    """
    from facenet_pytorch import InceptionResnetV1      # import local : models.py reste importable sans le paquet
    return InceptionResnetV1(pretrained=pretrained, classify=True, num_classes=n_classes,
                             dropout_prob=dropout_prob)