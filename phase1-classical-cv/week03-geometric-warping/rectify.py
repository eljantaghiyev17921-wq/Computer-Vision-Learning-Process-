"""
Week 3 - Document Rectification
================================

Detect a 4-corner document in a photo and warp it into a flat, top-down view.

This week OpenCV does the heavy geometry (getPerspectiveTransform,
warpPerspective, Canny, findContours) -- the learning is the PIPELINE and the
GEOMETRY LOGIC: ordering corners, choosing output size, selecting the right
contour.

Work top-to-bottom.
"""

from __future__ import annotations

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Step 1: Order 4 corners consistently as TL, TR, BR, BL
# ---------------------------------------------------------------------------
def order_points(pts: np.ndarray) -> np.ndarray:
    """Sort 4 (x, y) points into [top-left, top-right, bottom-right, bottom-left].

    findContours returns corners in arbitrary order, but the perspective
    transform needs them in a KNOWN order. Classic trick:
      - sum  = x + y : smallest -> top-left,    largest -> bottom-right
      - diff = x - y : smallest -> top-right,   largest -> bottom-left
        (note: some define diff = y - x; just be consistent)

    Args:
        pts: array of shape (4, 2) -- four (x, y) corner points.

    Returns:
        array of shape (4, 2), dtype float32, ordered TL, TR, BR, BL.

    Hints:
      s = pts.sum(axis=1)        # x+y for each point
      d = np.diff(pts, axis=1)   # x-y (or y-x) for each point
      use np.argmin / np.argmax to find which point is which corner.
    """
    # TODO: implement
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Step 2: Warp the 4 corners to a flat rectangle
# ---------------------------------------------------------------------------
def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a perspective transform so the 4 corners become a top-down rectangle.

    Steps:
      1. ordered = order_points(pts)  -> TL, TR, BR, BL
      2. Compute output width and height from the corner distances:
           widthA  = distance(BR, BL);  widthB  = distance(TR, TL)
           heightA = distance(TR, BR);  heightB = distance(TL, BL)
           maxWidth  = max(widthA, widthB);  maxHeight = max(heightA, heightB)
         (use np.linalg.norm or np.sqrt of squared differences)
      3. Build destination points -- the corners of a maxWidth x maxHeight rect:
           dst = [[0,0], [maxWidth-1,0], [maxWidth-1,maxHeight-1], [0,maxHeight-1]]
         (float32, same TL,TR,BR,BL order as `ordered`)
      4. M = cv2.getPerspectiveTransform(ordered, dst)
      5. return cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    Returns:
        The rectified (flat, top-down) image.
    """
    # TODO: implement
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Step 3: Find the document's 4-corner outline in a photo
# ---------------------------------------------------------------------------
def find_document_contour(image: np.ndarray) -> np.ndarray | None:
    """Locate the 4-corner outline of the document in a color image.

    Steps:
      1. gray = cvtColor BGR2GRAY
      2. blur = GaussianBlur (reduce noise so edges are clean)
      3. edges = cv2.Canny(blur, 75, 200)
      4. contours, _ = cv2.findContours(edges, RETR_LIST/EXTERNAL, CHAIN_APPROX_SIMPLE)
      5. sort contours by area (largest first), keep the top few
      6. for each big contour:
           peri = cv2.arcLength(c, True)
           approx = cv2.approxPolyDP(c, 0.02 * peri, True)
           if len(approx) == 4:   # found a quadrilateral!
               return approx.reshape(4, 2)
      7. return None if no 4-corner contour found.

    Returns:
        (4, 2) array of corner points, or None if not found.
    """
    # TODO: implement
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Step 4: End-to-end convenience function
# ---------------------------------------------------------------------------
def scan(image: np.ndarray) -> np.ndarray | None:
    """Detect the document and return its rectified top-down view.

    Combine find_document_contour + four_point_transform.
    Return None if no document was found.
    """
    # TODO: implement
    raise NotImplementedError
