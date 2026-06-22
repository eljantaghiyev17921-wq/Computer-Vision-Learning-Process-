"""
Week 2 - The Noise Suppression Pipeline
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Step 1: Convolution -- the engine of all spatial filtering
# ---------------------------------------------------------------------------
def convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    image = image.astype(np.float64)       # work in float to avoid overflow
    k = kernel.shape[0]                    # kernel side length
    half = k // 2                          # padding on each side
    h, w = image.shape

    padded = np.pad(image, pad_width=half, mode="reflect")
    output = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            window = padded[i:i + k, j:j + k]
            output[i, j] = np.sum(window * kernel)

    return np.clip(output, 0, 255).astype(np.uint8)

# ---------------------------------------------------------------------------
# Step 2: Gaussian blur
# ---------------------------------------------------------------------------
def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel = kernel / kernel.sum()
    return kernel

def gaussian_blur(image: np.ndarray, size: int = 5, sigma: float = 1.0) -> np.ndarray:
    kernel = gaussian_kernel(size, sigma)
    return convolve2d(image, kernel)

# ---------------------------------------------------------------------------
# Step 3: Median filter
# ---------------------------------------------------------------------------
def median_filter(image: np.ndarray, size: int = 3) -> np.ndarray:
    half = size // 2
    h, w = image.shape

    padded = np.pad(image, pad_width=half, mode="reflect")
    output = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            window = padded[i:i + size, j:j + size]
            output[i, j] = np.median(window)

    return output.astype(np.uint8)

# ---------------------------------------------------------------------------
# Step 4: Detect the noise type
# ---------------------------------------------------------------------------
def detect_noise_type(image: np.ndarray) -> str:
    total = image.size
    extremes = np.sum(image == 0) + np.sum(image == 255)
    fraction = extremes / total
    threshold = 0.01

    if fraction > threshold:
        return "salt_pepper"
    else:
        return "gaussian"

# ---------------------------------------------------------------------------
# Step 5: The pipeline
# ---------------------------------------------------------------------------
def denoise(image: np.ndarray) -> np.ndarray:
    noise_type = detect_noise_type(image)

    if noise_type == "salt_pepper":
        return median_filter(image, size=3)
    else:  # "gaussian"
        return gaussian_blur(image, size=5, sigma=1.0)
