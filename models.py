"""Modèles : wrapper de normalisation/resize, backbones torchvision pré-entraînés, CNN from scratch."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

IMAGENET_STATS = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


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


def tv_model(name, pretrained=True, n_classes=2):
    """Modèle torchvision (CNN ou ViT), pré-entraîné ImageNet ou initialisé aléatoirement, tête remplacée.

    Même architecture dans les deux cas : seule l'initialisation des poids change,
    ce qui permet de mesurer l'effet du pré-entraînement.
    """
    if pretrained:
        try:
            m = getattr(tvm, name)(weights="DEFAULT")
        except Exception as e:
            print(f"  ! poids ImageNet indisponibles pour {name} ({type(e).__name__}) -> init aléatoire")
            m = getattr(tvm, name)(weights=None)
    else:
        m = getattr(tvm, name)(weights=None)
    if hasattr(m, "fc"):                                   # ResNet
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif hasattr(m, "heads"):                              # ViT
        m.heads.head = nn.Linear(m.heads.head.in_features, n_classes)
    elif isinstance(m.classifier, nn.Linear):              # DenseNet
        m.classifier = nn.Linear(m.classifier.in_features, n_classes)
    else:                                                  # EfficientNet, MobileNet, ConvNeXt, VGG
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    return m


def tv_pretrained(name, n_classes=2):
    """Modèle torchvision pré-entraîné ImageNet, tête remplacée."""
    return tv_model(name, pretrained=True, n_classes=n_classes)


def tv_scratch(name, n_classes=2):
    """Même architecture torchvision, poids aléatoires (entraînement from scratch)."""
    return tv_model(name, pretrained=False, n_classes=n_classes)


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
