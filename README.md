# Weeks 1–3 Lab: Image Pixels, Filters, and Edges

**Course:** HCCGI / Computer Vision & Image Processing Lab  
**Student Identifier:** MK  
**Submission Date:** September 2026  

---

## 1. Setup & Dependency Instructions

### Prerequisites
- **Python:** Version 3.8+ (tested on Python 3.12)
- **Virtual Environment (Optional but Recommended):**
  ```bash
  python -m venv venv
  # On Windows:
  venv\Scripts\activate
  # On Linux/macOS:
  source venv/bin/activate
  ```

### Dependency Installation
Install required packages using `requirements.txt`:
```bash
pip install -r requirements.txt
```

`requirements.txt` contains:
- `opencv-python`
- `numpy`
- `matplotlib`

---

## 2. Exact Run Command

To execute the entire laboratory pipeline and generate all required output images, run the following command from the repository root:

```bash
python3 weeks01-03_image_lab.py
```
*(On Windows systems where `python3` alias is not set, `python weeks01-03_image_lab.py` can also be used).*

Individual tasks can also be run independently using the separate question modules:
- Question 1: `python question1.py`
- Question 2: `python question2.py`
- Question 3: `python question3.py`
- Question 4: `python question4.py`
- Question 5: `python question5.py`

---

## 3. Task 1 — Image Data Inspection Report

- **Image Path:** `images/original.jpg`
- **Width:** `341` pixels
- **Height:** `456` pixels
- **Channels:** `3` (Color depth)
- **NumPy Shape:** `[456, 341, 3]` (`[Height, Width, Channels]`)
- **Pixel Count:** `466,488` values (`456 * 341 * 3`)
- **Estimated Data Size:** `466,488` bytes (~455.55 KB) at 8 bits (1 byte) per channel
- **Color Order:** `"BGR"` (Default color space convention used by OpenCV `cv2.imread`)

### Explanation of Dimensions
- **Height (`456`):** Number of pixel rows in the image matrix along the Y-axis.
- **Width (`341`):** Number of pixel columns in the image matrix along the X-axis.
- **Channels (`3`):** 3 discrete color planes storing intensity values (0–255) in Blue, Green, and Red order respectively.

---

## 4. Task 2 — Color and Resolution Analysis

- **Original Dimensions:** `341 x 456` pixels
- **Downsampled Dimensions:** `170 x 228` pixels (Half original width and height)
- **Output File:** `outputs/pixel_views.png`

### Observations
1. **Lost Detail:** In the downsampled view (`170x228`), fine high-frequency spatial details—specifically the thin ruled notebook lines and subtle curves of the handwritten letters "HCCGI" and "M K"—become pixelated and anti-aliased, reducing text sharpness.
2. **Channel Difference:** In the **Red and Green channel** views, the light wall background and white AC unit body exhibit high intensity (bright pixels). In contrast, the **Blue channel** highlights the dark blue ink strokes of the handwriting with distinct contrast against the notebook paper, illustrating spectral channel isolation.

---

## 5. Task 3 — Image Adjustments & Thresholding

- **Settings Used:**
  - `brightness_delta`: `+40`
  - `contrast_factor`: `1.5`
  - `threshold`: `127`
- **Output File:** `outputs/adjustments.png`

### Adjustment Behavior & Analysis
1. **Brighter Result (`+40`):** Adds a constant offset of 40 to all pixel values. The image values are clipped to `[0, 255]` using `np.clip` to prevent overflow wrap-around. The wall and paper background appear visibly brighter.
2. **Higher-Contrast Result (`1.5x`):** Multiplies grayscale pixel values by a scalar factor of 1.5 before clipping to `[0, 255]`. Bright paper regions become brighter while dark ink strokes become darker, expanding the dynamic range and accentuating text readability.
3. **Threshold Behavior (`T = 127`):** Performs binary segmentation: pixels with grayscale intensity `> 127` (light wall and paper) are mapped to `255` (pure white), and pixels `<= 127` (dark ink strokes "HCCGI M K" and AC shadow) are mapped to `0` (pure black), creating a high-contrast binary document map.

---

## 6. Task 4 — Blur and Sobel Edge Detection

- **Mean Blur Kernel Size:** `5 x 5` (Positive odd integer)
- **Output File:** `outputs/blur_and_edges.png`

### Comparative Observations
1. **Visible Edge Comparison:** Along the top horizontal edge of the AC unit and the page border, the **Original Sobel Edge** detector generates sharp, bright magnitude lines. In the **Blurred Sobel Edge** map, the edge gradient response is smoothed out and slightly broader with lower peak magnitude.
2. **Detail Reduced by Blur:** Fine textures—such as ruled notebook lines and subtle wall molding patterns—are suppressed by the $5 \times 5$ mean filter as high-frequency noise, preserving only macroscopic object outlines (e.g., paper boundary and AC contour).

---

## 7. Task 5 — Reproducible Pipeline & Output Verification

Executing `weeks01-03_image_lab.py` automatically validates all input paths, creates `outputs/` if missing, runs Tasks 1 through 4 sequentially, and saves all outputs:
1. `outputs/pixel_views.png`
2. `outputs/adjustments.png`
3. `outputs/blur_and_edges.png`

---

## 8. Photograph & Repository Integrity

- **Photograph Authenticity:** The photograph `images/original.jpg` was provided by student **MK**. It features a handwritten note displaying:
  > **HCCGI**  
  > **M K**
- **Privacy & Safety:** Contains no private personal data or sensitive credentials.
- **External Citations:**
  - OpenCV Documentation: https://docs.opencv.org/
  - NumPy User Guide: https://numpy.org/doc/
  - Matplotlib Pyplot Tutorials: https://matplotlib.org/stable/tutorials/
