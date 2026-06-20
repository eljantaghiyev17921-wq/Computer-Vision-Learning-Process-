# Study Notes — OpenCV Image Processing (Bradski Ch. 5)

Covers: Smoothing · Morphology · Flood Fill · Resize · Image Pyramids · Threshold.
These are the classic building blocks. For each: what it is, the intuition, the
math, the OpenCV call, and when you'd reach for it.

---

## 1. Smoothing (Blurring) — p.109

**Goal:** reduce detail/noise by mixing each pixel with its neighbors. All four
are *neighborhood* operations (this is Week 2's core theme).

| Filter | How it combines neighbors | Linear? | Best for |
|--------|---------------------------|---------|----------|
| **Box / Average** (`cv2.blur`) | plain average of the window | yes | quick, cheap smoothing |
| **Gaussian** (`cv2.GaussianBlur`) | weighted avg, bell curve (near pixels count more) | yes | general smoothing, Gaussian noise |
| **Median** (`cv2.medianBlur`) | the median of the window | **no** | salt & pepper noise |
| **Bilateral** (`cv2.bilateralFilter`) | weight by distance AND intensity similarity | no | smoothing **while keeping edges** |

Key ideas:
- A **kernel** is the small grid of weights you slide over the image
  (**convolution**).
- **Gaussian** is controlled by **sigma (σ)**: bigger σ = wider bell = more blur.
- **Median** ignores outliers (one stray 0/255 can't move the middle value) —
  that's why it destroys salt & pepper that Gaussian only smears.
- **Bilateral** = Gaussian in space *times* a Gaussian on intensity difference,
  so pixels across a strong edge get ~0 weight → edge survives. Slowest.

```python
cv2.blur(img, (5, 5))
cv2.GaussianBlur(img, (5, 5), sigmaX=1.0)
cv2.medianBlur(img, 5)                 # ksize must be odd
cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)
```

---

## 2. Image Morphology — p.115

**Goal:** change the *shape* of structures in a (usually **binary**) image. You
slide a **structuring element** (kernel) and apply a min/max rule.

The two primitives:
- **Erosion** — pixel stays "on" only if **all** neighbors under the kernel are on.
  → shrinks white regions, removes small white specks, breaks thin connections.
- **Dilation** — pixel turns "on" if **any** neighbor is on.
  → grows white regions, fills small holes, joins nearby blobs.

> Mnemonic: **E**rosion **E**ats away. Dilation Daubs/expands.

Built from those two:
| Operation | = | Effect |
|-----------|---|--------|
| **Opening** | erode → dilate | removes small white noise (keeps big shapes' size) |
| **Closing** | dilate → erode | fills small black holes inside white shapes |
| **Morph gradient** | dilate − erode | outline/edge of shapes |
| **Top hat** | original − opening | bright details smaller than the kernel |
| **Black hat** | closing − original | dark details smaller than the kernel |

```python
k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
cv2.erode(img, k);  cv2.dilate(img, k)
cv2.morphologyEx(img, cv2.MORPH_OPEN, k)
cv2.morphologyEx(img, cv2.MORPH_CLOSE, k)
cv2.morphologyEx(img, cv2.MORPH_GRADIENT, k)
```
Use cases: clean up a thresholded mask, separate touching objects, extract
text strokes, denoise binary images before counting/contours.

---

## 3. Flood Fill — p.124

**Goal:** fill a **connected region** of similar-colored pixels, starting from a
**seed** point — exactly like the paint-bucket tool.

How it works: from the seed, spread to neighbors whose value is within a
tolerance (`loDiff`/`upDiff`) of the seed (or of the current pixel), and recolor
them. **Connectivity** (4 or 8 neighbors) decides how it spreads.

```python
# mask must be 2 px larger than the image in each dimension
mask = np.zeros((h + 2, w + 2), np.uint8)
cv2.floodFill(img, mask, seedPoint=(x, y), newVal=255,
              loDiff=10, upDiff=10, flags=4)
```
Notes:
- A non-zero **mask** can fence off where the fill is allowed to go.
- Use cases: segment a uniform region, "magic wand" selection, fill holes,
  measure a connected area, background removal on flat backgrounds.

---

## 4. Resize — p.129

**Goal:** change image dimensions. The interesting part is **interpolation** —
how you invent (upscale) or merge (downscale) pixel values.

| Method | Speed | Quality | Use when |
|--------|-------|---------|----------|
| `INTER_NEAREST` | fastest | blocky | masks/labels (must keep exact values) |
| `INTER_LINEAR` | fast | good | general **upscaling** (default) |
| `INTER_AREA` | — | best for **shrinking** | **downscaling** (avoids aliasing) |
| `INTER_CUBIC` | slower | smoother upscaling | quality upscaling |
| `INTER_LANCZOS4` | slowest | highest | when quality matters most |

```python
cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)     # shrink
cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)  # 2x up
```
Rules of thumb:
- **Shrinking → `INTER_AREA`.** **Enlarging → `INTER_CUBIC` or `INTER_LINEAR`.**
- For **label/segmentation masks** always use `INTER_NEAREST` (any averaging
  would invent fake class IDs).
- This matters a lot in Phase 2: every detector resizes inputs to a fixed size.

---

## 5. Image Pyramids — p.130

**Goal:** represent an image at **multiple scales** (resolutions). A pyramid is a
stack of progressively smaller (or larger) versions.

- **`pyrDown`** — blur (Gaussian) then drop every other row/col → image at **half**
  size. Repeating builds a **Gaussian pyramid** (coarser and coarser).
- **`pyrUp`** — upsample then blur → roughly **double** size (but detail lost in
  the downsample can't return).
- **Laplacian pyramid** — store the *difference* between a level and the upsampled
  next level. It captures the detail lost at each step, so you can perfectly
  **reconstruct** the original. Great for blending/compression.

```python
small = cv2.pyrDown(img)       # ~1/2 size
big   = cv2.pyrUp(small)       # ~2x size
laplacian = cv2.subtract(img, cv2.pyrUp(cv2.pyrDown(img)))
```
Why it matters: **multi-scale search.** Objects appear at different sizes; classic
detectors (and feature matching) scan a pyramid to find them at every scale.
This is the ancestor of multi-scale feature maps in modern detectors.

---

## 6. Threshold — p.135

**Goal:** turn a grayscale image into something simpler (often **binary**) by
comparing each pixel to a threshold value `T`. The classic first step of
"separate object from background."

**Basic types** (`cv2.threshold(img, T, maxval, type)`):
| Type | Rule |
|------|------|
| `THRESH_BINARY` | `> T → maxval`, else 0 |
| `THRESH_BINARY_INV` | inverse of above |
| `THRESH_TRUNC` | `> T → T`, else unchanged |
| `THRESH_TOZERO` | `> T → unchanged`, else 0 |
| `THRESH_TOZERO_INV` | inverse |

**Picking T automatically:**
- **Otsu** (`+ cv2.THRESH_OTSU`) — finds the T that best separates the two peaks
  of the histogram (minimizes within-class variance). Great for bimodal images.
  *(You'll implement this from scratch in Week 5.)*
- **Adaptive** (`cv2.adaptiveThreshold`) — computes a *different* T for each region
  (mean or Gaussian of the local neighborhood). Essential under **uneven lighting**
  where a single global T fails.

```python
_, bw = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
T, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
adap = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                             cv2.THRESH_BINARY, blockSize=11, C=2)
```

---

## How these connect to the rest of the programme
- **Threshold + Morphology + Flood Fill** → produce clean binary masks → feed
  **segmentation & object counting** (Week 5).
- **Pyramids + Resize** → multi-scale detection, and every CNN/detector input
  pipeline (Phase 2).
- **Smoothing** → pre-processing before edges (Week 4) and before thresholding
  (noise wrecks thresholds).

A very common classical pipeline:
`grayscale → blur → threshold (Otsu/adaptive) → morphology (clean mask) →
contours/counting`.
