# Week 1 — Image Arithmetic & Color Geometry

**Reading:** [Bradski] Ch. 1-3 · [Szeliski] Ch. 2.1
**Assignment:** The Manual Histogram Optimizer — implement **CLAHE** using only NumPy.
**Deliverable:** a script that normalizes exposure in low-light images.

---

## 1. Concepts to lock down this week

### 1.1 What an image actually is
An image is just an array of numbers. A grayscale image is a 2-D array of shape
`(H, W)`. A color image is 3-D, `(H, W, C)`.

- **Bit-depth** — how many bits encode one channel value. 8-bit ⇒ values `0..255`
  (`uint8`), the most common case. Higher bit-depth (10/12/16-bit) is used in
  medical/industrial/RAW sensor imaging for more dynamic range.
- **Channels** — grayscale has 1, RGB has 3, RGBA has 4.
- **Alpha channel** — a 4th channel encoding *opacity* (`0` = transparent,
  `255` = opaque). Not about color; about how this image blends over another.

> **OpenCV gotcha #1:** `cv2.imread` loads color as **BGR**, not RGB. If your
> image looks blue-tinted in matplotlib, that's why. Convert with
> `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` before plotting.

### 1.2 Image arithmetic
Adding/subtracting/blending images is just array math — but with a catch:
**saturation vs. wraparound**.

- `200 + 100` in `uint8` *wraps around* to `44` (mod 256) if you use plain NumPy
  `+`. That produces ugly artifacts.
- `cv2.add` **saturates** instead: `200 + 100 → 255`. Usually what you want for
  brightness.
- Blending two images: `out = alpha*A + (1-alpha)*B` (this is `cv2.addWeighted`).

> **Why it matters:** half of "weird image bugs" are silent `uint8` overflow.
> When doing math, cast to a wider type (`float32` or `int16`), compute, clip to
> `[0, 255]`, then cast back to `uint8`.

### 1.3 Color spaces — and why we leave RGB
RGB mixes *brightness* and *color* together in all three channels, which makes
"adjust brightness without changing color" awkward. Other spaces separate them:

| Space | Channels | Why you'd use it |
|-------|----------|------------------|
| **HSV** | Hue, Saturation, Value | Color-based thresholding/segmentation; **V** is brightness, isolated |
| **LAB** | Lightness, a*, b* | Perceptually uniform; **L** is brightness; great for contrast work |
| **YCrCb** | Luma (Y), Cr, Cb | Used in JPEG/video; **Y** is brightness, isolated from chroma |

> **Key insight for this week:** to fix *exposure/contrast* without wrecking
> colors, convert to a space with a dedicated brightness channel (LAB's **L** or
> YCrCb's **Y**), equalize only that channel, then convert back. Equalizing R, G,
> B independently shifts the colors.

---

## 2. The assignment: manual CLAHE

You'll build CLAHE step by step. Let's understand *why* it exists.

### 2.1 Histogram Equalization (HE) — the starting point
A histogram counts how many pixels have each intensity (0..255). A low-light
image has a histogram bunched up at the dark end. **Histogram equalization**
spreads those values out across the full range to boost contrast.

The math, in 4 steps:
1. **Histogram:** `h[i]` = number of pixels with intensity `i`, for `i in 0..255`.
2. **PDF:** `p[i] = h[i] / total_pixels` (probability of intensity `i`).
3. **CDF:** `cdf[i] = p[0] + p[1] + ... + p[i]` (running cumulative sum).
4. **Remap:** new intensity for each old intensity `i` is
   `T[i] = round(255 * cdf[i])`. Apply `T` as a lookup table to every pixel.

Intuition: the CDF *is* the mapping. Intensities where many pixels pile up get
stretched apart (steep CDF), flat regions get compressed.

### 2.2 Why plain HE fails → CLAHE
HE uses **one global histogram** for the whole image. Problems:
- A bright window in one corner dominates the histogram and washes out a dark
  room elsewhere.
- It **over-amplifies noise** in flat regions (a nearly-uniform patch gets its
  tiny variations blown up into visible grain).

**CLAHE = Contrast Limited Adaptive Histogram Equalization** fixes both:

1. **Adaptive ("AHE"):** split the image into a grid of **tiles** (e.g. 8×8).
   Compute a *separate* histogram + CDF per tile. Each region gets contrast
   tuned to its *local* content. (Solves the bright-corner problem.)

2. **Contrast Limited (the "CL"):** before building each tile's CDF, **clip** the
   histogram — cap any bin at a `clip_limit`. The total amount you chopped off
   gets **redistributed uniformly** across all bins. This caps how steep the CDF
   can get, which **limits noise amplification**. (Solves the noise problem.)

3. **Bilinear interpolation:** if you just applied each tile's mapping to its own
   pixels, you'd see hard seams at tile borders. So each pixel's output is a
   **bilinear blend** of the mappings from its 4 nearest tile centers. This is the
   trickiest part — it's fine to get the per-tile result working first, then add
   interpolation.

### 2.3 The clip-and-redistribute step (the heart of "CL")
```
clip_limit = some integer cap per bin   (derived from clip_limit parameter)
excess = sum(max(hist[i] - clip_limit, 0) for all i)   # total clipped mass
hist = min(hist, clip_limit)                            # clip every bin
hist += excess // 256                                   # redistribute evenly
# (optionally handle the remainder, excess % 256)
```

### 2.4 Suggested build order (don't do it all at once)
1. ✅ Global HE first (steps 1-4 above) — get comfortable with histogram → CDF →
   LUT. Verify against `cv2.equalizeHist`.
2. ✅ Tile-based AHE — loop over tiles, HE each independently, stitch back. You'll
   *see* the blocky seams. That's expected and educational.
3. ✅ Add clipping + redistribution — the contrast-limiting.
4. ✅ Add bilinear interpolation between tile mappings — removes the seams.
5. ✅ Compare your result against `cv2.createCLAHE(...).apply(...)`.

---

## 3. How to run

```bash
# from repo root, with venv active
python phase1-classical-cv/week01-image-arithmetic-color/run.py --image path/to/lowlight.jpg
```

Put a test low-light image somewhere (it won't be committed — see `.gitignore`).
Good sources: shoot a dim photo with your phone, or grab a public low-light
sample.

## 4. Acceptance checklist (what "done" looks like)
- [ ] `manual_equalize_hist` matches `cv2.equalizeHist` (visually + close mean).
- [ ] `manual_clahe` runs on a grayscale image with configurable
      `clip_limit` and `tile_grid_size`.
- [ ] Clipping is implemented (not just AHE) — noise in flat regions is *not*
      blown up.
- [ ] Bilinear interpolation — **no visible tile seams**.
- [ ] You apply it to the **L channel of LAB** (or **Y of YCrCb**) for color
      images, so colors are preserved.
- [ ] A side-by-side figure: original | global HE | your CLAHE | `cv2` CLAHE.

## 5. Stretch goals
- Make it work on color via LAB, and compare to equalizing RGB directly (see the
  color distortion for yourself).
- Profile your pure-NumPy version vs OpenCV's. How much slower? Where's the
  bottleneck?

---

When you've attempted the skeleton in `clahe.py`, push your code and I'll review
it — correctness, NumPy idioms, and where it can be vectorized.
