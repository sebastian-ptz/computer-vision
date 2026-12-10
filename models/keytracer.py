"""
keytracer.py - Canny edge detector (pure NumPy implementation).

Algorithm stages:
  Stage 1 — Gaussian blur:           Reduce noise with a 5x5 Gaussian filter.
  Stage 2 — Sobel gradients:         Compute gradient magnitude and direction.
  Stage 3 — Non-maximum suppression: Thin edges to 1-pixel width.
  Stage 4 — Double threshold:        Classify pixels as strong, weak, or none.
  Stage 5 — Hysteresis (BFS):        Keep weak pixels only if connected to strong ones.

overlay_edges uses direct array indexing (no cv2 needed).
"""

import logging
from collections import deque
from typing import Tuple

import numpy as np

logger = logging.getLogger("vision.keytracer")


# ---------------------------------------------------------------------------
# Sobel filter kernels
#
# Kx measures the gradient in the x-direction (horizontal edges):
#   [-1  0  1]
#   [-2  0  2]
#   [-1  0  1]
#
# Ky = Kx.T measures the gradient in the y-direction (vertical edges).
# ---------------------------------------------------------------------------
_KX = np.array([[-1, 0, 1],
                [-2, 0, 2],
                [-1, 0, 1]], dtype=np.float64)
_KY = _KX.T


def _convolve2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply a 2D convolution using a sliding window view with reflect padding.

    Returns a float64 array of the same spatial size as the input.

    Formula:
        output[i, j] = sum over (m, n): img[i+m, j+n] * kernel[m, n]
    """
    from numpy.lib.stride_tricks import sliding_window_view
    img_f = img.astype(np.float64)
    kh, kw = kernel.shape
    padded = np.pad(img_f, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode="reflect")
    windows = sliding_window_view(padded, (kh, kw))
    return (windows * kernel).sum(axis=(-2, -1))


def _gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Create a normalised 2D Gaussian kernel for blurring.

    Args:
        size  : Kernel side length in pixels (should be odd, e.g. 5).
        sigma : Standard deviation of the Gaussian in pixels.

    Formula:
        G(x, y) = exp( -(x^2 + y^2) / (2 * sigma^2) )
        Kernel is normalised so that all values sum to 1 (energy-preserving).
    """
    ax = np.arange(-(size // 2), size // 2 + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    # 2D Gaussian: G(x,y) = exp(-(x^2 + y^2) / (2*sigma^2))
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()   # normalise so weights sum to 1


class Keytracer:

    @staticmethod
    def trace_edges(
        gray: np.ndarray,
        low_threshold: int = 50,
        high_threshold: int = 150,
    ) -> np.ndarray:
        """Detect edges using the Canny algorithm.

        Returns a binary uint8 image where edge pixels are 255 and background is 0.

        Args:
            gray           : Grayscale input image (H, W) uint8.
            low_threshold  : Lower bound for hysteresis thresholding.
            high_threshold : Upper bound; pixels above this are definitely edges.
        """

        # ------------------------------------------------------------------
        # Stage 1: Gaussian blur
        # Smooth the image to suppress noise before gradient computation.
        # Kernel: 5x5 Gaussian with sigma=1.4 (matches OpenCV Canny default).
        # ------------------------------------------------------------------
        kernel  = _gaussian_kernel(size=5, sigma=1.4)
        blurred = _convolve2d(gray.astype(np.float64), kernel)
        logger.debug("Canny Stage 1: Gaussian blur done")

        # ------------------------------------------------------------------
        # Stage 2: Sobel gradients
        #
        # Gradient magnitude:
        #   |G| = sqrt(Gx^2 + Gy^2)
        #
        # Gradient direction (angle of steepest ascent, 0-180°):
        #   theta = arctan2(Gy, Gx) * 180/pi  mod 180
        # ------------------------------------------------------------------
        gx        = _convolve2d(blurred, _KX)
        gy        = _convolve2d(blurred, _KY)
        magnitude = np.sqrt(gx ** 2 + gy ** 2)
        # arctan2 returns angles in [-180, 180]; mod 180 maps to [0, 180]
        angle     = np.rad2deg(np.arctan2(gy, gx)) % 180
        logger.debug(
            "Canny Stage 2: magnitude range [%.1f, %.1f]",
            magnitude.min(), magnitude.max(),
        )

        # ------------------------------------------------------------------
        # Stage 3: Non-maximum suppression (NMS)
        #
        # For each pixel, keep its magnitude only if it is a local maximum
        # along the gradient direction.  The gradient direction is quantised
        # to the nearest 45° to allow simple neighbour indexing:
        #
        #   0°   → compare left  (col-1) and right (col+1)
        #   45°  → compare top-right and bottom-left
        #   90°  → compare top   (row-1) and bottom (row+1)
        #   135° → compare top-left and bottom-right
        #
        # This thins edges to exactly 1 pixel wide.
        # ------------------------------------------------------------------
        h, w = magnitude.shape
        nms = np.zeros_like(magnitude)

        # Quantise angle to nearest 45°, keeping range [0, 135]
        q_angle = (np.round(angle / 45) * 45).astype(np.int32) % 180

        # Zero-pad the magnitude array for safe neighbour access at borders
        mag_pad = np.pad(magnitude, 1, mode="constant", constant_values=0)

        # 0°: horizontal direction — neighbours at (row, col-1) and (row, col+1)
        mask0 = q_angle == 0
        nms = np.where(
            mask0
            & (magnitude >= mag_pad[1:h+1, 2:w+2])   # right neighbour
            & (magnitude >= mag_pad[1:h+1, 0:w]),     # left neighbour
            magnitude, nms,
        )

        # 45°: diagonal direction — neighbours at (row-1, col+1) and (row+1, col-1)
        mask45 = q_angle == 45
        nms = np.where(
            mask45
            & (magnitude >= mag_pad[0:h,   2:w+2])   # top-right
            & (magnitude >= mag_pad[2:h+2, 0:w]),     # bottom-left
            magnitude, nms,
        )

        # 90°: vertical direction — neighbours at (row-1, col) and (row+1, col)
        mask90 = q_angle == 90
        nms = np.where(
            mask90
            & (magnitude >= mag_pad[0:h,   1:w+1])   # top
            & (magnitude >= mag_pad[2:h+2, 1:w+1]),   # bottom
            magnitude, nms,
        )

        # 135°: anti-diagonal — neighbours at (row-1, col-1) and (row+1, col+1)
        mask135 = q_angle == 135
        nms = np.where(
            mask135
            & (magnitude >= mag_pad[0:h,   0:w])     # top-left
            & (magnitude >= mag_pad[2:h+2, 2:w+2]),  # bottom-right
            magnitude, nms,
        )
        logger.debug("Canny Stage 3: NMS done")

        # ------------------------------------------------------------------
        # Stage 4: Double threshold
        #
        # Classify each NMS pixel into one of three categories:
        #   strong : nms >= high_threshold  →  definite edge
        #   weak   : low_threshold <= nms < high_threshold  →  possible edge
        #   none   : nms < low_threshold  →  not an edge
        # ------------------------------------------------------------------
        strong = nms >= high_threshold
        weak   = (nms >= low_threshold) & (nms < high_threshold)
        logger.debug(
            "Canny Stage 4: strong=%d  weak=%d",
            int(strong.sum()), int(weak.sum()),
        )

        # ------------------------------------------------------------------
        # Stage 5: Hysteresis edge tracking (Breadth-First Search)
        #
        # Start from all strong pixels and expand into adjacent weak pixels.
        # A weak pixel becomes a confirmed edge only if it is 8-connected
        # to at least one strong (or already-confirmed) pixel.
        # ------------------------------------------------------------------
        output = np.zeros((h, w), dtype=np.uint8)
        output[strong] = 255

        # Seed the BFS queue with all strong pixel positions
        queue: deque[Tuple[int, int]] = deque()
        rows, cols = np.where(strong)
        for r, c in zip(rows.tolist(), cols.tolist()):
            queue.append((int(r), int(c)))

        # Work on a copy of `weak` so we can mark visited pixels
        weak_copy = weak.copy()

        while queue:
            r, c = queue.popleft()
            # Check all 8 neighbours
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and weak_copy[nr, nc]:
                        output[nr, nc] = 255
                        weak_copy[nr, nc] = False   # mark as visited
                        queue.append((nr, nc))

        edge_count = int((output == 255).sum())
        logger.info("Canny: %d edge pixels found", edge_count)
        return output

    @staticmethod
    def overlay_edges(
        color_img: np.ndarray,
        edges: np.ndarray,
        color: Tuple[int, int, int] = (0, 255, 255),
    ) -> np.ndarray:
        """Overlay the detected edges onto a colour image.

        All pixels that are edge pixels in `edges` (value == 255) are replaced
        with `color` in a copy of `color_img`.

        Args:
            color_img : BGR colour image (H, W, 3) uint8.
            edges     : Binary edge map (H, W) uint8, values 0 or 255.
            color     : BGR colour for the drawn edges.

        Returns:
            Copy of color_img with edges coloured.
        """
        overlay = color_img.copy()
        overlay[edges != 0] = color
        return overlay
