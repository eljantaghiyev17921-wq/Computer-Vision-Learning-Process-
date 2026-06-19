"""
Runner / visual harness for Week 1 CLAHE.

Usage:
    python run.py --image path/to/lowlight.jpg

It shows a side-by-side comparison so you can judge your implementation against
OpenCV's built-ins. Your job is to make the functions in clahe.py work; this
script just calls them and plots the results.
"""

import argparse

import cv2
import matplotlib.pyplot as plt
import numpy as np

import clahe


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 1 CLAHE visual harness")
    parser.add_argument("--image", required=True, help="path to a (low-light) image")
    parser.add_argument("--clip", type=float, default=2.0, help="clip limit")
    parser.add_argument("--grid", type=int, default=8, help="tile grid size (NxN)")
    args = parser.parse_args()

    bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"Could not read image: {args.image}")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    grid = (args.grid, args.grid)

    panels: list[tuple[str, np.ndarray]] = [("Original (gray)", gray)]

    # --- Global HE: yours vs OpenCV ---
    try:
        panels.append(("Your global HE", clahe.manual_equalize_hist(gray)))
    except NotImplementedError:
        print("[skip] manual_equalize_hist not implemented yet")
    panels.append(("cv2.equalizeHist", cv2.equalizeHist(gray)))

    # --- CLAHE: yours vs OpenCV ---
    try:
        panels.append(("Your CLAHE", clahe.manual_clahe(gray, args.clip, grid)))
    except NotImplementedError:
        print("[skip] manual_clahe not implemented yet")
    ref = cv2.createCLAHE(clipLimit=args.clip, tileGridSize=grid).apply(gray)
    panels.append(("cv2 CLAHE", ref))

    cols = len(panels)
    plt.figure(figsize=(4 * cols, 4))
    for i, (title, img) in enumerate(panels, start=1):
        plt.subplot(1, cols, i)
        plt.imshow(img, cmap="gray", vmin=0, vmax=255)
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
