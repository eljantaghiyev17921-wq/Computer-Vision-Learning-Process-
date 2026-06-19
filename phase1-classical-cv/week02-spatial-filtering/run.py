"""
Runner / visual harness for Week 2: the Noise Suppression Pipeline.

Usage:
    python run.py --image path/to/clean.jpg

It corrupts your image with BOTH noise types, runs your denoise() on each, and
shows the results. It also prints what your detect_noise_type() decided, so you
can check it against ground truth.
"""

import argparse

import cv2
import matplotlib.pyplot as plt
import numpy as np

import filters
import noise


def show(panels: list[tuple[str, np.ndarray]], suptitle: str) -> None:
    cols = len(panels)
    plt.figure(figsize=(4 * cols, 4))
    plt.suptitle(suptitle)
    for i, (title, img) in enumerate(panels, start=1):
        plt.subplot(1, cols, i)
        plt.imshow(img, cmap="gray", vmin=0, vmax=255)
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()


def try_call(fn, *args):
    try:
        return fn(*args)
    except NotImplementedError:
        print(f"[skip] {fn.__name__} not implemented yet")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 2 noise suppression harness")
    parser.add_argument("--image", required=True, help="path to a CLEAN image")
    args = parser.parse_args()

    bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"Could not read image: {args.image}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    sp = noise.add_salt_pepper(gray, amount=0.05)
    gauss = noise.add_gaussian(gray, sigma=20.0)

    for label, noisy, truth in [("Salt & Pepper", sp, "salt_pepper"),
                                ("Gaussian", gauss, "gaussian")]:
        detected = try_call(filters.detect_noise_type, noisy)
        if detected is not None:
            ok = "OK" if detected == truth else "WRONG"
            print(f"{label}: detector said '{detected}' (truth '{truth}') -> {ok}")

        cleaned = try_call(filters.denoise, noisy)
        panels = [("Clean", gray), (f"+ {label}", noisy)]
        if cleaned is not None:
            panels.append(("Your denoise()", cleaned))
        show(panels, f"{label} noise")

    plt.show()


if __name__ == "__main__":
    main()
