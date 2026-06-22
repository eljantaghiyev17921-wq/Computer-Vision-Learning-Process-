"""
Week 2 - Noise Suppression Pipeline (ALL IN ONE FILE)
=====================================================

Everything in one place so you can just click the Run button (or Ctrl+F5):
  - noise generators (salt & pepper, gaussian)
  - your from-scratch filters (convolve2d, gaussian, median)
  - noise detector + denoise pipeline
  - a main() that loads an image, corrupts it, cleans it, and shows the results

HOW TO USE:
  1. Put an image named "test.png" (or change IMAGE_NAME below) in THIS folder.
  2. Click the Run button (top-right) or press Ctrl+F5.
  3. Two windows pop up (salt & pepper, gaussian). Press any key to advance/close.
"""

from pathlib import Path

import cv2
import numpy as np


# ===========================================================================
# CONFIG -- change the image file name here if needed
# ===========================================================================
IMAGE_NAME = "test.png"


# ===========================================================================
# Noise generators (to create test data)
# ===========================================================================
def add_salt_pepper(image: np.ndarray, amount: float = 0.05) -> np.ndarray:
    out = image.copy()
    num = int(amount * image.size)
    ys = np.random.randint(0, image.shape[0], num // 2)
    xs = np.random.randint(0, image.shape[1], num // 2)
    out[ys, xs] = 255  # salt
    ys = np.random.randint(0, image.shape[0], num // 2)
    xs = np.random.randint(0, image.shape[1], num // 2)
    out[ys, xs] = 0    # pepper
    return out


def add_gaussian(image: np.ndarray, mean: float = 0.0, sigma: float = 20.0) -> np.ndarray:
    noise = np.random.normal(mean, sigma, image.shape)
    out = image.astype(np.float64) + noise
    return np.clip(out, 0, 255).astype(np.uint8)


# ===========================================================================
# Your from-scratch filters
# ===========================================================================
def convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    image = image.astype(np.float64)
    k = kernel.shape[0]
    half = k // 2
    h, w = image.shape

    padded = np.pad(image, pad_width=half, mode="reflect")
    output = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            window = padded[i:i + k, j:j + k]
            output[i, j] = np.sum(window * kernel)

    return np.clip(output, 0, 255).astype(np.uint8)


def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return kernel / kernel.sum()


def gaussian_blur(image: np.ndarray, size: int = 5, sigma: float = 1.0) -> np.ndarray:
    return convolve2d(image, gaussian_kernel(size, sigma))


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


def detect_noise_type(image: np.ndarray) -> str:
    total = image.size
    extremes = np.sum(image == 0) + np.sum(image == 255)
    fraction = extremes / total
    return "salt_pepper" if fraction > 0.01 else "gaussian"


def denoise(image: np.ndarray) -> np.ndarray:
    if detect_noise_type(image) == "salt_pepper":
        return median_filter(image, size=3)
    return gaussian_blur(image, size=5, sigma=1.0)


# ===========================================================================
# Main -- runs when you click the Run button
# ===========================================================================
def main() -> None:
    here = Path(__file__).parent
    image_path = here / IMAGE_NAME

    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(
            f"Could not read image at: {image_path}\n"
            f"Put an image named '{IMAGE_NAME}' in this folder, "
            f"or change IMAGE_NAME at the top of the file."
        )
    print("Image loaded! Shape:", img.shape)

    # Make two noisy versions, then clean each with your pipeline.
    sp = add_salt_pepper(img, amount=0.05)
    gauss = add_gaussian(img, sigma=20.0)

    for label, noisy, truth in [("Salt & Pepper", sp, "salt_pepper"),
                                ("Gaussian", gauss, "gaussian")]:
        detected = detect_noise_type(noisy)
        ok = "OK" if detected == truth else "WRONG"
        print(f"{label}: detector said '{detected}' (truth '{truth}') -> {ok}")

        cleaned = denoise(noisy)

        # Stack the three images side by side into one window.
        combined = np.hstack([img, noisy, cleaned])
        cv2.imshow(f"{label}  |  Original | Noisy | Denoised", combined)
        cv2.waitKey(0)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
