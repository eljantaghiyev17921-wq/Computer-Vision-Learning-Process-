# Week 2 — Spatial Filtering & Kernels

**Reading:** [Bradski] Ch. 5 · [Szeliski] Ch. 3.2
**Assignment:** The Noise Suppression Pipeline.
**Deliverable:** a system that *identifies* the noise type (Salt & Pepper vs.
Gaussian) and applies the *mathematically appropriate* filter to clean it.

---

## 1. Concepts to lock down this week

### 1.1 What "spatial filtering" means
Last week you worked on pixels **one at a time** (a histogram just counts values).
This week, the output of each pixel depends on its **neighborhood** — the pixels
around it. That's *spatial* filtering: the spatial arrangement matters.

The tool for this is a **kernel** (a.k.a. filter / mask): a small grid of numbers
(e.g. 3×3) that you slide over the image. At each position you combine the kernel
with the pixels underneath it to produce one output pixel.

### 1.2 Convolution — the engine of all of CV
This is *the* most important concept in the whole field — it's literally the "C"
in CNN (Convolutional Neural Network) that you'll meet in Phase 2. Master it now.

**The operation, step by step:**
1. Place the kernel centered on a pixel.
2. Multiply each kernel value by the image pixel beneath it.
3. Sum all those products → that sum is the new value of the center pixel.
4. Slide one pixel over and repeat for every pixel.

**Tiny example.** A 3×3 *box blur* kernel (averages the neighborhood):
```
1/9 * | 1 1 1 |
      | 1 1 1 |
      | 1 1 1 |
```
Each output pixel becomes the average of itself and its 8 neighbors → image gets
smoother. Change the numbers in the kernel and you get blur, sharpen, edge
detection... the kernel *is* the operation.

**Two details that trip everyone up:**
- **Padding / borders:** the kernel hangs off the edge at image borders. You must
  decide what to do — pad with zeros, replicate the edge pixel, or reflect. The
  choice affects the border. (`np.pad` does this.)
- **Convolution vs. correlation:** true convolution *flips* the kernel 180° before
  sliding; correlation does not. For *symmetric* kernels (like Gaussian/box) they
  give the same result, so people often say "convolution" loosely. Know the
  difference exists.

### 1.3 The three filters you must understand

| Filter | Kernel? | Linear? | Best at | Weakness |
|--------|---------|---------|---------|----------|
| **Gaussian blur** | Yes (bell-shaped weights) | Linear | Smoothing **Gaussian** noise | Blurs edges |
| **Median blur** | No (sorts neighborhood) | **Non-linear** | Killing **Salt & Pepper** noise | Slower; can erase fine texture |
| **Bilateral** | Yes (two weight terms) | Non-linear | Smoothing **while keeping edges sharp** | Slow; more params |

**Gaussian blur** — weights neighbors by a 2-D bell curve: nearby pixels count
more than far ones. Controlled by **sigma (σ)**: bigger σ = wider bell = blurrier.
It's a weighted average, so it *spreads* outliers rather than removing them.

> **Separability trick:** a 2-D Gaussian = a 1-D Gaussian applied horizontally,
> then vertically. That turns a `k×k` convolution into two `k×1` passes — much
> faster. Worth knowing; not required for your first version.

**Median blur** — instead of averaging, it takes the **median** of the
neighborhood. Why this matters: a salt pixel (255) or pepper pixel (0) is an
extreme outlier. An *average* gets dragged toward it; a *median* just ignores it
(the sorted middle value is unaffected by one crazy value). This is why median is
the textbook answer for salt & pepper.

**Bilateral** — like Gaussian, but each neighbor's weight depends on **two**
things: how *close* it is (space) AND how *similar* its intensity is (range). A
neighbor across a strong edge has very different intensity, so it gets near-zero
weight → the edge is preserved while flat regions smooth out. Edge-preserving
denoising.

### 1.4 The two noise types (the heart of the assignment)

| | Salt & Pepper (impulse) | Gaussian (additive) |
|---|---|---|
| **Looks like** | random pure-black & pure-white specks | a fine, grainy "TV static" over everything |
| **Cause** | dead pixels, bit errors in transmission | sensor heat, low light, electronic noise |
| **In the histogram** | sharp **spikes at 0 and 255** | every pixel value nudged by a small random amount (spread/blur of the histogram) |
| **Right filter** | **Median** (outlier-killer) | **Gaussian** or **Bilateral** (averaging) |

> **Why filter choice is not arbitrary:** using Gaussian blur on salt & pepper
> just *smears* the bright/dark dots into gray blobs (the average is polluted by
> the outlier). Using median on Gaussian noise wastes detail. Matching the filter
> to the noise is the whole point of this assignment.

---

## 2. The assignment: a noise suppression pipeline

You'll build a small system that:
1. **Detects** whether an image has Salt & Pepper or Gaussian noise.
2. **Applies** the appropriate filter automatically.

### 2.1 How to detect Salt & Pepper vs. Gaussian
Salt & Pepper leaves a fingerprint: an unusually high count of pixels at *exactly*
0 and *exactly* 255. So a workable detector:
- Build the histogram (you already have `compute_histogram` from Week 1 — reuse it!).
- Measure the fraction of pixels at the extremes (value 0 and value 255).
- If that fraction is clearly above what a normal image would have → **Salt & Pepper**.
- Otherwise, if the image is noisy but the extremes are normal → **Gaussian**.

(There are fancier statistical tests, but the extreme-spike heuristic is the
intended, intuitive approach. You can refine it as a stretch goal.)

### 2.2 Build order (don't do it all at once)
1. ✅ Write `convolve2d` from scratch (the core skill). Test it with a box blur and
   compare to `cv2.filter2D`.
2. ✅ Write `gaussian_kernel` (generate the bell-shaped weights) and `gaussian_blur`
   (apply it via your `convolve2d`). Compare to `cv2.GaussianBlur`.
3. ✅ Write `median_filter` from scratch. Compare to `cv2.medianBlur`.
4. ✅ Write `detect_noise_type` using the histogram heuristic.
5. ✅ Write `denoise` that ties it together: detect → pick filter → clean.
6. ✅ Test on images you've deliberately corrupted with each noise type (helper
   provided in `noise.py`).

---

## 3. How to run

```bash
python phase1-classical-cv/week02-spatial-filtering/run.py --image path/to/clean.jpg
```
The runner will add both noise types to your image, run your `denoise` on each,
and show before/after panels so you can judge the result against OpenCV.

## 4. Acceptance checklist
- [ ] `convolve2d` implemented from scratch, handles borders, matches `cv2.filter2D`
      on a box blur.
- [ ] `gaussian_kernel` produces correct weights (sums to 1) for a given size/sigma.
- [ ] `gaussian_blur` (built on your convolution) matches `cv2.GaussianBlur` closely.
- [ ] `median_filter` from scratch matches `cv2.medianBlur`.
- [ ] `detect_noise_type` correctly labels deliberately-corrupted images.
- [ ] `denoise` picks the right filter automatically and visibly cleans each type.
- [ ] You can *explain why* median beats Gaussian on salt & pepper.

## 5. Stretch goals
- Implement the **separable** Gaussian (two 1-D passes) and time the speed-up vs.
  the naive 2-D convolution.
- Implement a basic **bilateral filter** and show it preserves edges better than
  Gaussian on Gaussian-noisy images.
- Make `detect_noise_type` robust: what if an image has *both* noise types?

---

When you've attempted the TODOs in `filters.py`, push and I'll review your
convolution implementation, vectorization, and the detection heuristic.
