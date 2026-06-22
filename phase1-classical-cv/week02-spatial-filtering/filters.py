"""
Week 2 - The Noise Suppression Pipeline
========================================

Implement spatial filters from scratch (NumPy only) and a small system that
detects the noise type in an image and applies the right filter.

OpenCV is allowed for I/O and for *checking* your work (cv2.filter2D,
cv2.GaussianBlur, cv2.medianBlur) -- never inside your own implementations.

Work top-to-bottom. The big skill this week is `convolve2d`; everything builds
on it.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Step 1: Convolution -- the engine of all spatial filtering
# ---------------------------------------------------------------------------
def convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
  # --- Setup ---
    image = image.astype(np.float64)      # cast to float so multiply/sum can't overflow uint8
    k = kernel.shape[0]                    # kernel side length (e.g. 3 for a 3x3)
    half = k // 2                          # padding needed on each side (3//2 = 1)
    h, w = image.shape                     # image height and width

    # --- Step 1: pad so the kernel fits at edges/corners ---
    # "reflect" mirrors edge pixels outward, avoiding fake values at the border.
    padded = np.pad(image, pad_width=half, mode="reflect")

    # --- Make the empty output (same size as the ORIGINAL image) ---
    output = np.zeros_like(image)

    # --- Step 2: slide the kernel over every pixel ---
    for i in range(h):                     # loop over each output row
        for j in range(w):                 # loop over each output column
            # Grab the k x k window of the PADDED image whose top-left is (i, j).
            # Because of padding, this window is always full, even at corners.
            window = padded[i:i + k, j:j + k]

            # Multiply the window by the kernel element-by-element, then sum.
            # That single number is the convolution result for pixel (i, j).
            output[i, j] = np.sum(window * kernel)

    # --- Step 3: keep it a valid image ---
    # Clip anything outside [0, 255], then cast back to uint8.
    return np.clip(output, 0, 255).astype(np.uint8)
    # TODO: implement
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Step 2: Gaussian blur (linear filter -> good for Gaussian noise)
# ---------------------------------------------------------------------------
def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
     # 1-D array of offsets centered on 0.
    # For size=5 -> [-2, -1, 0, 1, 2];  for size=3 -> [-1, 0, 1]
    ax = np.arange(size) - size // 2

    # Turn the 1-D offsets into 2-D coordinate grids.
    # xx holds the x-offset of every cell, yy holds the y-offset.
    xx, yy = np.meshgrid(ax, ax)

    # Apply the Gaussian formula to every cell at once (vectorized).
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))

    # Normalize so all weights sum to 1 (preserves brightness).
    kernel = kernel / kernel.sum()

    return kernel
    raise NotImplementedError


def gaussian_blur(image: np.ndarray, size: int = 5, sigma: float = 1.0) -> np.ndarray:
    kernel = gaussian_kernel(size, sigma)   # 1. build the bell-shaped weights
    return convolve2d(image, kernel)
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Step 3: Median filter (non-linear -> kills salt & pepper)
# ---------------------------------------------------------------------------
def median_filter(image: np.ndarray, size: int = 3) -> np.ndarray:
    """Replace each pixel with the MEDIAN of its (size x size) neighborhood.

    This is NOT a convolution (there's no kernel to multiply) -- it's a sorting
    operation. For each pixel, gather the neighborhood window, take np.median,
    and that's the output.

    Why it beats Gaussian on salt & pepper: the median ignores extreme outliers
    (a single 0 or 255 doesn't move the middle value), whereas an average gets
    dragged toward them.

    Pad the borders like in convolve2d. Compare to cv2.medianBlur.
    """
    # TODO: implement
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Step 4: Detect the noise type
# ---------------------------------------------------------------------------
def detect_noise_type(image: np.ndarray) -> str:
    """Classify the noise as 'salt_pepper' or 'gaussian'.

    Heuristic (the intended approach):
      - Salt & Pepper leaves an abnormal number of pixels at EXACTLY 0 and 255.
      - Compute the fraction of pixels at the extremes (value == 0 or == 255).
      - If that fraction exceeds a threshold -> 'salt_pepper', else 'gaussian'.

    You can reuse your Week 1 compute_histogram here, or use np.mean on masks.
    Pick/tune the threshold by testing on the corrupted images from noise.py.

    Returns: 'salt_pepper' or 'gaussian'.
    """
    # TODO: implement
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Step 5: The pipeline
# ---------------------------------------------------------------------------
def denoise(image: np.ndarray) -> np.ndarray:
    """Detect the noise type and apply the mathematically appropriate filter.

      - 'salt_pepper' -> median_filter
      - 'gaussian'    -> gaussian_blur (stretch: bilateral for edge preservation)

    Returns the cleaned image.
    """
    # TODO: implement
    raise NotImplementedError
