"""
Week 1 - The Manual Histogram Optimizer
========================================

Implement CLAHE (Contrast Limited Adaptive Histogram Equalization) using ONLY
NumPy. OpenCV is allowed for I/O and for *checking* your work, never for the
algorithm itself.

Work top-to-bottom: each function builds on the previous one. Read the docstrings,
fill in the TODOs, and run `run.py` to see your results.

Rule for this assignment: no cv2.equalizeHist / cv2.createCLAHE inside these
functions. Use them only in tests/comparisons.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Step 1: Global Histogram Equalization
# ---------------------------------------------------------------------------
def compute_histogram(channel: np.ndarray) -> np.ndarray:
    """Return the 256-bin intensity histogram of an 8-bit grayscale channel.

    Args:
        channel: 2-D uint8 array, shape (H, W), values 0..255.

    Returns:
        1-D int array of length 256 where hist[i] = count of pixels equal to i.

    Hint: np.bincount(channel.ravel(), minlength=256) does this in one line.
          Try writing it yourself first to feel the mechanics, then compare.
    """
    # TODO: implement
    raise NotImplementedError


def compute_cdf(hist: np.ndarray) -> np.ndarray:
    """Turn a histogram into a normalized CDF mapped to 0..255.

    Steps:
      1. cdf = cumulative sum of hist        (np.cumsum)
      2. normalize so the last value -> 255  (divide by total pixels, * 255)
      3. round and cast to uint8 -> this is your lookup table T[i]

    Returns:
        1-D uint8 array of length 256: the intensity remapping table.
    """
    # TODO: implement
    raise NotImplementedError


def manual_equalize_hist(channel: np.ndarray) -> np.ndarray:
    """Apply global histogram equalization to a grayscale channel.

    Combine compute_histogram + compute_cdf to build a lookup table, then apply
    it: out = lut[channel]  (NumPy fancy indexing applies the LUT to every pixel).

    Verify: this should closely match cv2.equalizeHist(channel).
    """
    # TODO: implement
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Step 2 & 3: Contrast-limited histogram for a single tile
# ---------------------------------------------------------------------------
def clip_histogram(hist: np.ndarray, clip_limit: int) -> np.ndarray:
    """Clip every bin to clip_limit and redistribute the excess uniformly.

    Steps:
      1. excess = total amount above clip_limit across all bins
      2. clip:   hist = np.minimum(hist, clip_limit)
      3. redistribute: add (excess // 256) to every bin
         (optionally spread the remainder, excess % 256, too)

    Returns:
        The clipped + redistributed histogram (same length, 256).
    """
    # TODO: implement
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Step 4: Full CLAHE with tiling + bilinear interpolation
# ---------------------------------------------------------------------------
def manual_clahe(
    channel: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization, from scratch.

    High-level algorithm:
      1. Split the image into tile_grid_size tiles (e.g. 8x8).
      2. For each tile: histogram -> clip_histogram -> CDF/LUT. Store the LUT.
      3. For each output pixel: find the 4 nearest tile-center LUTs and
         bilinearly blend their outputs (this removes tile seams).

    Build incrementally:
      - First version: apply each tile's LUT to its own pixels (blocky seams OK).
      - Then add bilinear interpolation to smooth the seams.

    Note on clip_limit: OpenCV scales it by tile pixel count. A reasonable
    mapping is:  actual_clip = max(1, int(clip_limit * tile_h * tile_w / 256)).

    Returns:
        2-D uint8 array, the CLAHE-enhanced channel.
    """
    # TODO: implement (start simple: per-tile, then add interpolation)
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Step 5: Apply to color images without distorting color
# ---------------------------------------------------------------------------
def clahe_color(
    bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE to a BGR color image via the L channel of LAB.

    Steps (cv2 only for the color-space conversion):
      1. lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB); split L, a, b
      2. L = manual_clahe(L, clip_limit, tile_grid_size)
      3. merge L, a, b back and convert LAB -> BGR

    Why not equalize B, G, R directly? Try it as a stretch goal and observe the
    color shift.
    """
    # TODO: implement
    raise NotImplementedError
