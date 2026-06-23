"""
Runner / visual harness for Week 3: Document Rectification.

Usage:
    python run.py --image path/to/card.jpg

Shows the original with the detected outline drawn on it, next to the rectified
(flat, top-down) result.
"""

import argparse

import cv2
import numpy as np

import rectify


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 3 document rectification")
    parser.add_argument("--image", required=True, help="path to a photo of a document")
    args = parser.parse_args()

    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Could not read image: {args.image}")

    try:
        corners = rectify.find_document_contour(image)
    except NotImplementedError:
        raise SystemExit("find_document_contour not implemented yet")

    if corners is None:
        print("No 4-corner document found. Try a clearer photo / contrasting background.")
        cv2.imshow("Original", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # Draw the detected outline on a copy of the original.
    outlined = image.copy()
    cv2.drawContours(outlined, [corners.astype(int)], -1, (0, 255, 0), 3)

    warped = rectify.four_point_transform(image, corners)

    cv2.imshow("Detected outline", outlined)
    cv2.imshow("Rectified (top-down)", warped)
    print("Press any key on an image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
