"""
Weeks 1-3 Lab: Image Pixels, Filters, and Edges
Course: Image Processing / Computer Vision Lab

Required Submission Script: weeks01-03_image_lab.py
Contains exact function signatures for automated validation and rubric evaluation.
"""

import os
import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

from PIL import Image, ImageDraw, ImageFont


def _load_bgr(image_path: str) -> np.ndarray:
    """Load image file and return BGR numpy array."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    if HAS_CV2:
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Failed to load image from {image_path}")
        return img
    else:
        pil_img = Image.open(image_path).convert('RGB')
        rgb = np.array(pil_img)
        return rgb[:, :, ::-1].copy()


def _bgr2gray(bgr_img: np.ndarray) -> np.ndarray:
    """Convert BGR image to 8-bit grayscale array."""
    if HAS_CV2:
        return cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    else:
        b, g, r = bgr_img[:, :, 0], bgr_img[:, :, 1], bgr_img[:, :, 2]
        gray = 0.114 * b + 0.587 * g + 0.299 * r
        return np.clip(gray, 0, 255).astype(np.uint8)


def _bgr2rgb(bgr_img: np.ndarray) -> np.ndarray:
    """Convert BGR to RGB."""
    if HAS_CV2:
        return cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    else:
        return bgr_img[:, :, ::-1].copy()


def _resize(img: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    """Resize image to new width and height."""
    if HAS_CV2:
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        is_gray = len(img.shape) == 2
        pil_img = Image.fromarray(img)
        res = pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        return np.array(res)


def _mean_blur(gray_img: np.ndarray, kernel_size: int) -> np.ndarray:
    """Apply mean blur filter with kernel size (k x k)."""
    if HAS_CV2:
        return cv2.blur(gray_img, (kernel_size, kernel_size))
    else:
        # Fast box blur implementation using PIL ImageFilter.BoxBlur
        from PIL import ImageFilter
        pil_img = Image.fromarray(gray_img)
        radius = kernel_size // 2
        blurred = pil_img.filter(ImageFilter.BoxBlur(radius))
        return np.array(blurred)


def _sobel_edges(gray_img: np.ndarray) -> np.ndarray:
    """Calculate Sobel edge magnitude map."""
    if HAS_CV2:
        sobel_x = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray_img, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.hypot(sobel_x, sobel_y)
        normalized = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
        return normalized.astype(np.uint8)
    else:
        # Standard Sobel convolution using numpy pad
        h, w = gray_img.shape
        padded = np.pad(gray_img.astype(np.float64), 1, mode='edge')
        kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
        ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

        gx = np.zeros((h, w), dtype=np.float64)
        gy = np.zeros((h, w), dtype=np.float64)

        for i in range(3):
            for j in range(3):
                gx += kx[i, j] * padded[i:i+h, j:j+w]
                gy += ky[i, j] * padded[i:i+h, j:j+w]

        mag = np.hypot(gx, gy)
        if mag.max() > 0:
            mag = (mag / mag.max()) * 255.0
        return mag.astype(np.uint8)


def _save_montage_pil(panels: list, rows: int, cols: int, title: str, output_path: str):
    """Fallback high-res montage renderer using PIL ImageDraw."""
    thumb_w, thumb_h = 400, 300
    title_height = 60
    header_height = 40
    padding = 20

    montage_w = cols * thumb_w + (cols + 1) * padding
    montage_h = title_height + rows * (thumb_h + header_height) + (rows + 1) * padding

    canvas = Image.new('RGB', (montage_w, montage_h), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)

    # Draw main title
    draw.rectangle([(0, 0), (montage_w, title_height)], fill=(30, 41, 59))
    draw.text((montage_w // 2, title_height // 2), title, fill=(255, 255, 255), anchor="mm")

    idx = 0
    for r in range(rows):
        for c in range(cols):
            if idx >= len(panels):
                break
            label, img_arr = panels[idx]
            idx += 1

            x = padding + c * (thumb_w + padding)
            y = title_height + padding + r * (thumb_h + header_height + padding)

            # Convert numpy panel image to PIL RGB
            if len(img_arr.shape) == 2:
                panel_img = Image.fromarray(img_arr).convert('RGB')
            else:
                panel_img = Image.fromarray(img_arr)

            panel_resized = panel_img.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)

            # Draw card header
            draw.rectangle([(x, y), (x + thumb_w, y + header_height)], fill=(226, 232, 240))
            draw.text((x + thumb_w // 2, y + header_height // 2), label, fill=(15, 23, 42), anchor="mm")

            # Paste image
            canvas.paste(panel_resized, (x, y + header_height))
            draw.rectangle([(x, y), (x + thumb_w, y + header_height + thumb_h)], outline=(203, 213, 225), width=2)

    canvas.save(output_path, dpi=(300, 300))


def inspect_image(image_path: str) -> dict:
    """Load the image and return its measured image-data properties."""
    img = _load_bgr(image_path)

    height, width = img.shape[0], img.shape[1]
    channels = img.shape[2] if len(img.shape) == 3 else 1
    shape_list = [height, width, channels]
    pixel_count = height * width * channels
    estimated_bytes = height * width * channels
    color_order = "BGR"

    result = {
        "width": width,
        "height": height,
        "channels": channels,
        "shape": shape_list,
        "pixel_count": pixel_count,
        "estimated_bytes": estimated_bytes,
        "color_order": color_order
    }

    print("=== Task 1: Image Inspection ===")
    print(f"Path: {image_path}")
    print(f"Dimensions: {width} x {height}")
    print(f"Channels: {channels}")
    print(f"Shape: {shape_list}")
    print(f"Pixel Count: {pixel_count:,}")
    print(f"Estimated Bytes: {estimated_bytes:,} bytes")
    print(f"Color Order: {color_order}")
    print("================================")

    return result


def create_pixel_views(image_path: str, output_dir: str) -> dict:
    """Create the labeled channel, grayscale, and downsampled views."""
    os.makedirs(output_dir, exist_ok=True)

    bgr = _load_bgr(image_path)
    height, width = bgr.shape[:2]
    original_size = [width, height]

    rgb = _bgr2rgb(bgr)
    b_ch, g_ch, r_ch = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]

    red_view = np.zeros_like(rgb)
    red_view[:, :, 0] = r_ch

    green_view = np.zeros_like(rgb)
    green_view[:, :, 1] = g_ch

    blue_view = np.zeros_like(rgb)
    blue_view[:, :, 2] = b_ch

    gray = _bgr2gray(bgr)

    down_w = width // 2
    down_h = height // 2
    downsampled_size = [down_w, down_h]
    downsampled = _resize(rgb, down_w, down_h)

    output_path = os.path.join(output_dir, "pixel_views.png")

    if HAS_MATPLOTLIB:
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle("Task 2: Color Channels & Resolution Analysis", fontsize=16, fontweight='bold')

        axes[0, 0].imshow(red_view)
        axes[0, 0].set_title("Red Channel View", fontsize=12, fontweight='bold', color='darkred')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(green_view)
        axes[0, 1].set_title("Green Channel View", fontsize=12, fontweight='bold', color='darkgreen')
        axes[0, 1].axis('off')

        axes[0, 2].imshow(blue_view)
        axes[0, 2].set_title("Blue Channel View", fontsize=12, fontweight='bold', color='darkblue')
        axes[0, 2].axis('off')

        axes[1, 0].imshow(gray, cmap='gray')
        axes[1, 0].set_title(f"Grayscale View ({width}x{height})", fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')

        axes[1, 1].imshow(downsampled)
        axes[1, 1].set_title(f"Downsampled View ({down_w}x{down_h})", fontsize=12, fontweight='bold', color='purple')
        axes[1, 1].axis('off')

        axes[1, 2].imshow(rgb)
        axes[1, 2].set_title(f"Original RGB View ({width}x{height})", fontsize=12, fontweight='bold')
        axes[1, 2].axis('off')

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        panels = [
            ("Red Channel View", red_view),
            ("Green Channel View", green_view),
            ("Blue Channel View", blue_view),
            (f"Grayscale View ({width}x{height})", gray),
            (f"Downsampled View ({down_w}x{down_h})", downsampled),
            (f"Original RGB View ({width}x{height})", rgb),
        ]
        _save_montage_pil(panels, 2, 3, "Task 2: Color Channels & Resolution Analysis", output_path)

    result = {
        "original_size": original_size,
        "downsampled_size": downsampled_size,
        "output_path": output_path
    }

    print(f"Task 2 output written to {output_path}")
    return result


def create_adjustments(
    image_path: str,
    output_dir: str,
    brightness_delta: int = 40,
    contrast_factor: float = 1.5,
    threshold: int = 127,
) -> dict:
    """Create labeled brightness, contrast, and threshold results."""
    if not (0 <= threshold <= 255):
        raise ValueError(f"Threshold must be between 0 and 255, got {threshold}")

    os.makedirs(output_dir, exist_ok=True)

    bgr = _load_bgr(image_path)
    gray = _bgr2gray(bgr)

    brighter = np.clip(gray.astype(np.int16) + brightness_delta, 0, 255).astype(np.uint8)
    contrast = np.clip(gray.astype(np.float32) * contrast_factor, 0, 255).astype(np.uint8)

    if HAS_CV2:
        _, thresholded = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    else:
        thresholded = np.where(gray > threshold, 255, 0).astype(np.uint8)

    output_path = os.path.join(output_dir, "adjustments.png")

    if HAS_MATPLOTLIB:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle("Task 3: Brightness, Contrast & Threshold Adjustments", fontsize=16, fontweight='bold')

        axes[0, 0].imshow(gray, cmap='gray')
        axes[0, 0].set_title("Original Grayscale", fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(brighter, cmap='gray')
        axes[0, 1].set_title(f"Brighter (Delta = +{brightness_delta})", fontsize=12, fontweight='bold', color='darkorange')
        axes[0, 1].axis('off')

        axes[1, 0].imshow(contrast, cmap='gray')
        axes[1, 0].set_title(f"Higher Contrast (Factor = {contrast_factor}x)", fontsize=12, fontweight='bold', color='purple')
        axes[1, 0].axis('off')

        axes[1, 1].imshow(thresholded, cmap='gray')
        axes[1, 1].set_title(f"Binary Threshold (T = {threshold})", fontsize=12, fontweight='bold', color='darkgreen')
        axes[1, 1].axis('off')

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        panels = [
            ("Original Grayscale", gray),
            (f"Brighter (Delta = +{brightness_delta})", brighter),
            (f"Higher Contrast (Factor = {contrast_factor}x)", contrast),
            (f"Binary Threshold (T = {threshold})", thresholded),
        ]
        _save_montage_pil(panels, 2, 2, "Task 3: Brightness, Contrast & Threshold Adjustments", output_path)

    result = {
        "brightness_delta": brightness_delta,
        "contrast_factor": contrast_factor,
        "threshold": threshold,
        "output_path": output_path
    }

    print(f"Task 3 output written to {output_path}")
    return result


def create_blur_and_edges(
    image_path: str,
    output_dir: str,
    kernel_size: int = 5,
) -> dict:
    """Create labeled grayscale, mean-blur, and Sobel-edge results."""
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")

    os.makedirs(output_dir, exist_ok=True)

    bgr = _load_bgr(image_path)
    gray = _bgr2gray(bgr)

    blurred = _mean_blur(gray, kernel_size)

    edges_original = _sobel_edges(gray)
    edges_blurred = _sobel_edges(blurred)

    output_path = os.path.join(output_dir, "blur_and_edges.png")

    if HAS_MATPLOTLIB:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(f"Task 4: Mean Blur & Sobel Edge Detection (Kernel = {kernel_size}x{kernel_size})", fontsize=16, fontweight='bold')

        axes[0, 0].imshow(gray, cmap='gray')
        axes[0, 0].set_title("1. Original Grayscale", fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(blurred, cmap='gray')
        axes[0, 1].set_title(f"2. Mean Blurred ({kernel_size}x{kernel_size})", fontsize=12, fontweight='bold', color='teal')
        axes[0, 1].axis('off')

        axes[1, 0].imshow(edges_original, cmap='gray')
        axes[1, 0].set_title("3. Sobel Edges (Original)", fontsize=12, fontweight='bold', color='firebrick')
        axes[1, 0].axis('off')

        axes[1, 1].imshow(edges_blurred, cmap='gray')
        axes[1, 1].set_title("4. Sobel Edges (Blurred)", fontsize=12, fontweight='bold', color='navy')
        axes[1, 1].axis('off')

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        panels = [
            ("1. Original Grayscale", gray),
            (f"2. Mean Blurred ({kernel_size}x{kernel_size})", blurred),
            ("3. Sobel Edges (Original)", edges_original),
            ("4. Sobel Edges (Blurred)", edges_blurred),
        ]
        _save_montage_pil(panels, 2, 2, f"Task 4: Mean Blur & Sobel Edge Detection (Kernel = {kernel_size}x{kernel_size})", output_path)

    result = {
        "kernel_size": kernel_size,
        "output_path": output_path
    }

    print(f"Task 4 output written to {output_path}")
    return result


def run_lab(image_path: str, output_dir: str) -> dict:
    """Run Tasks 1–4 and return their results together."""
    os.makedirs(output_dir, exist_ok=True)

    t1 = inspect_image(image_path)
    t2 = create_pixel_views(image_path, output_dir)
    t3 = create_adjustments(image_path, output_dir)
    t4 = create_blur_and_edges(image_path, output_dir)

    return {
        "task1": t1,
        "task2": t2,
        "task3": t3,
        "task4": t4
    }


def main() -> None:
    """Run the lab using the required repository paths."""
    image_path = os.path.join("images", "original.jpg")
    output_dir = "outputs"

    print("==========================================================")
    print("      EXECUTING WEEKS 01-03 IMAGE LAB PIPELINE           ")
    print("==========================================================")

    results = run_lab(image_path, output_dir)

    print("==========================================================")
    print("             PIPELINE COMPLETED SUCCESSFULLY!             ")
    print("==========================================================")


if __name__ == "__main__":
    main()
