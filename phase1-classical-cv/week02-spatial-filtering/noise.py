"""
Helper utilities to corrupt a clean image with known noise types, so you can
test your detector and filters against ground truth.

These are PROVIDED (you don't have to implement them) -- they generate the test
data. Feel free to read them to understand exactly what each noise type does to
the pixels.
"""

from __future__ import annotations

import numpy as np


def add_salt_pepper(image: np.ndarray, amount: float = 0.05) -> np.ndarray:
    """Add salt & pepper noise: set `amount` fraction of pixels to 0 or 255.

    Args:
        image: 2-D uint8 grayscale image.
        amount: fraction of pixels to corrupt (split half salt, half pepper).
    """
    out = image.copy()
    n = image.size
    num = int(amount * n)

    # Salt (255)
    coords = (
        np.random.randint(0, image.shape[0], num // 2),
        np.random.randint(0, image.shape[1], num // 2),
    )
    out[coords] = 255

    # Pepper (0)
    coords = (
        np.random.randint(0, image.shape[0], num // 2),
        np.random.randint(0, image.shape[1], num // 2),
    )
    out[coords] = 0
    return out


def add_gaussian(image: np.ndarray, mean: float = 0.0, sigma: float = 20.0) -> np.ndarray:
    """Add Gaussian (additive) noise: nudge every pixel by a small random amount.

    Args:
        image: 2-D uint8 grayscale image.
        mean: mean of the noise (usually 0).
        sigma: standard deviation -- bigger = noisier.
    """
    noise = np.random.normal(mean, sigma, image.shape)
    out = image.astype(np.float64) + noise
    return np.clip(out, 0, 255).astype(np.uint8)
