"""MNIST loader with Hinton's label-in-pixels trick for FF.

For Forward-Forward classification on MNIST, the standard trick is to
overwrite the first 10 pixels of the image with a one-hot encoding of the
label. The network then learns "this image with this label embedded is
real" (positive) vs "this image with a wrong label embedded is fake"
(negative).

We expose:
  - load_mnist(root, batch_size): plain train/val DataLoader
  - embed_label(images, labels, n_classes): returns images with
    label-pixels overwritten
  - make_negative_labels(true_labels, n_classes): same shape, wrong label
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def load_mnist(root: str | Path, batch_size: int, num_workers: int = 0):
    transform = transforms.Compose([
        transforms.ToTensor(),                 # [0,1] floats, [1, 28, 28]
    ])
    root = str(root)
    train = datasets.MNIST(root, train=True, download=True, transform=transform)
    val = datasets.MNIST(root, train=False, download=True, transform=transform)
    train_loader = DataLoader(
        train, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, drop_last=False,
    )
    val_loader = DataLoader(
        val, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, drop_last=False,
    )
    return train_loader, val_loader


def embed_label(images: torch.Tensor, labels: torch.Tensor,
                n_classes: int = 10) -> torch.Tensor:
    """Overwrite first n_classes pixels of each flattened image with a one-hot
    of the label. images: [B, 1, 28, 28] or [B, 784] -> [B, 784].
    """
    B = images.shape[0]
    flat = images.reshape(B, -1).clone()
    flat[:, :n_classes] = 0.0
    flat[torch.arange(B, device=labels.device), labels] = flat.max().item() or 1.0
    return flat


def make_negative_labels(true_labels: torch.Tensor, n_classes: int = 10):
    """Random wrong labels, same shape as true_labels."""
    offsets = torch.randint(1, n_classes, true_labels.shape,
                            device=true_labels.device)
    return (true_labels + offsets) % n_classes
