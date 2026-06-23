# Week 3 — Geometric Invariance & Warping

**Reading:** [Bradski] Ch. 6 · [Szeliski] Ch. 2.3
**Assignment:** Document Rectification.
**Deliverable:** detect a 4-corner object (ID card / license plate / paper) in a
photo and warp it into a perfectly flat, top-down view — like a scanner.

---

## 1. Concepts to lock down this week

### 1.1 What "geometric transform" means
So far (Weeks 1-2) you changed pixel *values* (brightness, blur). This week you
change pixel *positions* — moving, rotating, stretching, and "un-tilting" the
image. The pixels keep their colors; they just land in new places.

A transform maps each input coordinate `(x, y)` to a new output coordinate
`(x', y')`. The *rule* for that mapping is captured in a small **matrix**.

### 1.2 The transform hierarchy (each adds freedom)
| Transform | What it can do | Keeps... | Matrix |
|-----------|----------------|----------|--------|
| **Translation** | shift | everything, just moved | 2×3 |
| **Euclidean** (rigid) | shift + rotate | sizes & angles | 2×3 |
| **Similarity** | + uniform scale | angles, shape | 2×3 |
| **Affine** | + shear/non-uniform scale | **parallel lines stay parallel** | 2×3 |
| **Perspective** (homography) | + "tilt"/foreshortening | **straight lines stay straight** | 3×3 |

The two that matter this week:

**Affine** — think of skewing a rectangle into a parallelogram. Parallel lines
*stay parallel*. Defined by **3 point-pairs** (where 3 input points land). Used
for rotate/scale/shear.

**Perspective (Homography)** — think of how a rectangular sign photographed at an
angle looks like a *trapezoid* (the far edge appears smaller). Parallel lines can
**converge** (like railway tracks meeting at the horizon). This is what we need to
"un-tilt" a document. Defined by **4 point-pairs**.

> **Why 4 points for perspective?** A homography has 8 degrees of freedom. Each
> point gives 2 equations (x and y), so 4 points → 8 equations → solvable. That's
> why document rectification needs the document's **4 corners**.

### 1.3 The homography matrix (the math, lightly)
A perspective transform uses a 3×3 matrix `H` with **homogeneous coordinates**
(we tack on a 1):
```
[x']   [h11 h12 h13]   [x]
[y'] = [h21 h22 h23] · [y]
[w']   [h31 h32 h33]   [1]
```
Then you divide by `w'` to get the real pixel position: `(x'/w', y'/w')`. That
final **division** is what creates the perspective foreshortening (far things
shrink). Affine transforms have the bottom row fixed at `[0 0 1]`, so `w'`=1 and
there's no division — hence no foreshortening.

You won't hand-solve `H`. OpenCV's `cv2.getPerspectiveTransform(src, dst)` computes
it from your 4 corner pairs, and `cv2.warpPerspective` applies it. Your job is the
**engineering around it**: find the corners, order them correctly, and choose the
output size.

### 1.4 Image Pyramids (also on this week's reading)
A pyramid is the same image at multiple resolutions (`cv2.pyrDown` halves,
`cv2.pyrUp` doubles). Relevant here because detecting the document is often easier
(and faster) on a **downscaled** copy; you then scale the found corners back up to
the full-res image for a crisp final warp. See `NOTES_image_processing.md` from
Week 2 for the pyramid refresher.

---

## 2. The assignment: document rectification

Goal: photo of a tilted card/paper → flat, top-down, cropped image of just that
document. This is exactly how scanner apps (CamScanner etc.) work.

### 2.1 The pipeline
```
photo
  │  grayscale + blur            (reduce noise so edges are clean)
  ▼
edges  (Canny)                   (find boundaries)
  │  find contours
  ▼
largest 4-corner contour         (that's the document outline)
  │  order the 4 corners (TL, TR, BR, BL)
  ▼
perspective transform            (warp those 4 corners to a rectangle)
  ▼
flat top-down document
```

### 2.2 The tricky part: ordering the corners
`getPerspectiveTransform` needs your 4 source corners in a **known order** that
matches your 4 destination corners — conventionally **top-left, top-right,
bottom-right, bottom-left**. But `findContours` returns them in arbitrary order.
So you must sort them. A classic trick:
- **Sum** of (x+y): smallest = **top-left**, largest = **bottom-right**.
- **Difference** (x−y): smallest = **top-right**, largest = **bottom-left**.

(You'll implement this in `order_points`.)

### 2.3 Choosing the output size
The warped rectangle's width/height should match the document's real proportions.
Compute them from the corner distances:
- width  = max(distance(BR, BL), distance(TR, TL))
- height = max(distance(TR, BR), distance(TL, BL))

Then your destination points are simply the corners of a
`width × height` rectangle.

### 2.4 Build order
1. ✅ `order_points` — sort 4 messy points into TL, TR, BR, BL. Test on hand-made
   points first.
2. ✅ `four_point_transform` — given an image + 4 ordered corners, compute the
   output size, build dst points, call `getPerspectiveTransform` +
   `warpPerspective`.
3. ✅ `find_document_contour` — grayscale → blur → Canny → contours → pick the
   largest contour that approximates to **4 points**.
4. ✅ Tie together: detect corners → transform → show the flat result.

> Allowed to use OpenCV here: `cv2.getPerspectiveTransform`, `cv2.warpPerspective`,
> `cv2.Canny`, `cv2.findContours`, `cv2.approxPolyDP`. The *learning* this week is
> the geometry + pipeline logic, not re-deriving the homography solver. (Stretch
> goal below if you want to go deeper.)

---

## 3. How to run
```bash
python phase1-classical-cv/week03-geometric-warping/run.py --image path/to/card.jpg
```
Take a photo of an ID card, business card, book, or sheet of paper on a
contrasting background, tilted at an angle. The script shows the detected outline
and the rectified top-down result.

## 4. Acceptance checklist
- [ ] `order_points` returns corners as TL, TR, BR, BL for any input order.
- [ ] `four_point_transform` produces a flat, correctly-proportioned image.
- [ ] `find_document_contour` locates a 4-corner document in a real photo.
- [ ] End to end: a tilted document photo becomes a clean top-down scan.
- [ ] You can explain *why* perspective (not affine) is required here.

## 5. Stretch goals
- Detect on a `pyrDown`-ed image for speed, then scale corners back up.
- Implement the **homography solve** yourself (set up the 8×8 linear system and
  solve with `np.linalg.solve`) instead of `getPerspectiveTransform`.
- Auto-enhance the output: adaptive threshold to make it look like a B&W scan.

---

When you've attempted `rectify.py`, push and I'll review the corner-ordering math,
the contour selection, and the transform.
