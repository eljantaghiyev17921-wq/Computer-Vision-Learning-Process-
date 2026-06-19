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
    """Convolve a 2-D grayscale image with a 2-D kernel.

    Algorithm:
      1. Pad the image so the kernel can be centered on edge/corner pixels.
         Use half = kernel_size // 2 of padding on each side (np.pad, e.g.
         mode="reflect" or "edge").
      2. For each output pixel (i, j): take the kernel-sized window of the
         padded image at that location, multiply elementwise by the kernel,
         and sum -> output[i, j].
      3. Clip to [0, 255] and return as uint8.

    Tips:
      - Work in float (cast image to float64) to avoid overflow, clip at the end.
      - A double for-loop is fine for your FIRST version (correctness first).
      - Stretch: vectorize with np.lib.stride_tricks.sliding_window_view.

    Assume a square, odd-sized kernel (3x3, 5x5, ...).
    """
    # TODO: implement
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Step 2: Gaussian blur (linear filter -> good for Gaussian noise)
# ---------------------------------------------------------------------------
def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Build a (size x size) 2-D Gaussian kernel that sums to 1.

    For each offset (x, y) from the center, the weight is:
        exp(-(x^2 + y^2) / (2 * sigma^2))
    Then NORMALIZE: divide the whole kernel by its sum so the weights add to 1
    (so the image's overall brightness is preserved).

    Hint: build coordinate grids with np.arange / np.meshgrid centered on 0.
    """
    # TODO: implement
    raise NotImplementedError


def gaussian_blur(image: np.ndarray, size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Apply Gaussian blur by convolving the image with a Gaussian kernel.

    Just combine gaussian_kernel + convolve2d. Compare to cv2.GaussianBlur.
    """
    # TODO: implement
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
