# Study Notes — OpenCV Image Transforms (Bradski)

Covers the "Image Transforms" chapter. Grouped into 4 themes so it's easier to
hold in your head:

1. **Edges & derivatives:** Convolution, Sobel, Laplace, Canny
2. **Shape detection:** Hough Transforms
3. **Geometric warps:** Remap; Stretch/Shrink/Warp/Rotate; CartToPolar; LogPolar
4. **Frequency & misc:** DFT, DCT, Integral Images, Distance Transform, Hist Eq

---

## THEME 1 — Edges & derivatives

### Convolution (p.144)
The engine you already built in Week 2: slide a kernel over the image,
multiply-and-sum. Every transform below is "just" a clever choice of kernel.

### Gradients & Sobel derivatives (p.148)
A **gradient** measures how fast brightness changes. Big change = an edge.
- **Sobel** kernels approximate the derivative in x (vertical edges) and y
  (horizontal edges), while also smoothing a little (noise-resistant).
- Combine: `magnitude = sqrt(Gx^2 + Gy^2)`, `direction = atan2(Gy, Gx)`.
- `cv2.Sobel(img, cv2.CV_64F, dx, dy, ksize)` — use a signed type (CV_64F) so
  negative gradients aren't clipped to 0.
- **Scharr** is a more accurate 3x3 variant (`cv2.Scharr`).

### Laplace (p.150)
The **second** derivative — responds to where the gradient itself changes fastest.
Detects edges in *all directions at once* (no separate x/y). More noise-sensitive,
so blur first. `cv2.Laplacian(img, cv2.CV_64F)`. Also used for blur detection
(low Laplacian variance = blurry image).

### Canny (p.151)
The gold-standard edge detector — a multi-stage pipeline:
1. Gaussian blur (denoise)
2. Sobel gradients (magnitude + direction)
3. **Non-maximum suppression** (thin fat edges to 1px)
4. **Double threshold + hysteresis**: strong edges kept; weak edges kept only if
   connected to a strong one.
`cv2.Canny(img, low, high)` — ratio low:high around 1:2 or 1:3 is typical.
*(This is Week 4's main tool, and the first step in Week 3's document detection.)*

---

## THEME 2 — Shape detection

### Hough Transforms (p.153)
Find **lines/circles** even when broken or noisy, by voting in a parameter space.
- Idea: every edge point "votes" for all the lines that could pass through it.
  Real lines collect many votes (a peak); noise doesn't.
- `cv2.HoughLinesP` (probabilistic line segments), `cv2.HoughCircles`.
- Uses: lane lines, document/table edges, detecting round parts. *(Week 4 uses
  Hough Circles to measure mechanical parts.)*

---

## THEME 3 — Geometric warps  (THIS WEEK)

### Remap (p.162)
The most general warp: you supply two maps, `mapX` and `mapY`, telling OpenCV
"for output pixel (x,y), go sample the input at (mapX[x,y], mapY[x,y])."
Every other warp is a special case of remap. `cv2.remap`. Used for lens
distortion correction, custom/funhouse warps.

### Stretch, Shrink, Warp, and Rotate (p.163)
The everyday geometric ops:
- **Resize** (stretch/shrink) — `cv2.resize` (interpolation matters; see Week 2).
- **Affine** — rotate/scale/shear; parallel lines stay parallel. 2x3 matrix,
  needs **3** point pairs. `cv2.getAffineTransform` + `cv2.warpAffine`.
  Rotation helper: `cv2.getRotationMatrix2D`.
- **Perspective (homography)** — handles camera tilt; parallel lines can
  converge; rectangle -> trapezoid. 3x3 matrix, needs **4** point pairs.
  `cv2.getPerspectiveTransform` + `cv2.warpPerspective`.
  **This is the core of your Week 3 document-rectification assignment.**

### CartToPolar / PolarToCart (p.172)
Convert between Cartesian (x, y) and polar (radius, angle) representations of
gradient vectors or images. `cv2.cartToPolar` is handy for getting gradient
magnitude+direction in one call.

### LogPolar (p.174)
Remaps an image into log-polar space, where **rotation becomes a vertical shift**
and **scaling becomes a horizontal shift**. Makes some matching tasks
rotation/scale-invariant. (Roughly mimics how the human retina samples.)

---

## THEME 4 — Frequency domain & misc (advanced; skim for intuition)

### Discrete Fourier Transform — DFT (p.177)
Re-expresses an image as a sum of **sine waves** (frequencies). Low frequencies =
smooth areas; high frequencies = edges/detail. Filtering becomes easy in this
domain (remove a frequency band = blur/sharpen). `cv2.dft` / `cv2.idft`.
Great for periodic-noise removal. Convolution in space = multiplication in
frequency (the deep reason FFT-based filtering is fast).

### Discrete Cosine Transform — DCT (p.182)
A cousin of DFT using only cosines; concentrates energy into few coefficients.
**The math behind JPEG compression.** `cv2.dct`.

### Integral Images (p.182)
A precomputed table where each cell holds the sum of all pixels above-and-left.
Lets you compute the **sum of any rectangle in O(1)** (4 lookups). Powers fast
box-filtering and the classic Viola-Jones face detector. `cv2.integral`.

### Distance Transform (p.185)
For a binary image, replaces each foreground pixel with its **distance to the
nearest background pixel**. Uses: finding object centers/skeletons, and as a
marker step before **Watershed** segmentation. `cv2.distanceTransform`.
*(You'll use this in Week 5's overlapping-object counter.)*

### Histogram Equalization
Redistributes intensities to boost contrast (you built this manually in Week 1).
`cv2.equalizeHist`; adaptive version `cv2.createCLAHE`.

---

## How this maps to your programme
- **Sobel / Laplace / Canny / Hough** → Week 4 (edges & structure).
- **Affine / Perspective / Remap** → Week 3 (this week — warping).
- **Distance Transform** → Week 5 (watershed segmentation).
- **Histogram Equalization** → Week 1 (done).
- **DFT / DCT / Integral images** → good background; DCT explains JPEG, integral
  images explain fast detectors.
```
```
