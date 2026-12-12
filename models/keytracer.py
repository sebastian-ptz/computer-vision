"""
keytracer.py - Canny edge detector (pure NumPy implementation)

Stages: Gaussian blur → Sobel gradients → NMS → double threshold → hysteresis (BFS)
"""

import logging
from collections import deque
from typing import Tuple

import numpy as np

logger = logging.getLogger("vision.keytracer")


# Sobel kernels: Kx = horizontal gradient, Ky = Kx.T = vertical gradient
_KX = np.array([[-1, 0, 1],
                [-2, 0, 2],
                [-1, 0, 1]], dtype=np.float64)
_KY = _KX.T


def _convolve2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2D convolution with reflect padding. Formula: output[i,j] = sum(img[i+m,j+n] * kernel[m,n])"""
    from numpy.lib.stride_tricks import sliding_window_view
    img_f = img.astype(np.float64)
    kh, kw = kernel.shape
    padded  = np.pad(img_f, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode="reflect")
    windows = sliding_window_view(padded, (kh, kw))
    return (windows * kernel).sum(axis=(-2, -1))


def _gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Normalised 2D Gaussian kernel. G(x,y) = exp(-(x^2+y^2) / (2*sigma^2))"""
    ax = np.arange(-(size // 2), size // 2 + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    kernel  = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()


class Keytracer:

    @staticmethod
    def trace_edges(
        gray: np.ndarray,
        low_threshold: int = 50,
        high_threshold: int = 150,
    ) -> np.ndarray:
        """Detect edges using the Canny algorithm

        Returns binary uint8 edge map (255 = edge, 0 = background)

        Args:
            gray           : Grayscale input (H, W) uint8
            low_threshold  : Lower hysteresis bound
            high_threshold : Upper hysteresis bound (definite edges)
        """

        # Stage 1: Gaussian blur (5x5, sigma=1.4)
        blurred = _convolve2d(gray.astype(np.float64), _gaussian_kernel(size=5, sigma=1.4))
        logger.debug("Canny Stage 1: Gaussian blur done")

        # Stage 2: Sobel gradients
        # |G| = sqrt(Gx^2 + Gy^2), theta = arctan2(Gy, Gx) * 180/pi  mod 180
        gx        = _convolve2d(blurred, _KX)
        gy        = _convolve2d(blurred, _KY)
        magnitude = np.sqrt(gx ** 2 + gy ** 2)
        angle     = np.rad2deg(np.arctan2(gy, gx)) % 180
        logger.debug(
            "Canny Stage 2: magnitude range [%.1f, %.1f]",
            magnitude.min(), magnitude.max(),
        )

        # Stage 3: Non-maximum suppression
        h, w    = magnitude.shape
        nms     = np.zeros_like(magnitude)
        q_angle = (np.round(angle / 45) * 45).astype(np.int32) % 180
        mag_pad = np.pad(magnitude, 1, mode="constant", constant_values=0)

        nms = np.where(
            (q_angle == 0)  # 0°→left/right
            & (magnitude >= mag_pad[1:h+1, 2:w+2])
            & (magnitude >= mag_pad[1:h+1, 0:w]),
            magnitude, nms,
        )
        nms = np.where(
            (q_angle == 45)  # 45°→top-right/bottom-left
            & (magnitude >= mag_pad[0:h,   2:w+2])
            & (magnitude >= mag_pad[2:h+2, 0:w]),
            magnitude, nms,
        )
        nms = np.where(
            (q_angle == 90)  # 90°→top/bottom
            & (magnitude >= mag_pad[0:h,   1:w+1])
            & (magnitude >= mag_pad[2:h+2, 1:w+1]),
            magnitude, nms,
        )
        nms = np.where(
            (q_angle == 135)  # 135°→top-left/bottom-right
            & (magnitude >= mag_pad[0:h,   0:w])
            & (magnitude >= mag_pad[2:h+2, 2:w+2]),
            magnitude, nms,
        )
        logger.debug("Canny Stage 3: NMS done")

        # Stage 4: Double threshold — strong: >= high, weak: [low, high), none: < low
        strong = nms >= high_threshold
        weak   = (nms >= low_threshold) & (nms < high_threshold)
        logger.debug("Canny Stage 4: strong=%d  weak=%d", int(strong.sum()), int(weak.sum()))

        # Stage 5: Hysteresis via BFS — accept weak pixels 8-connected to strong pixels
        output = np.zeros((h, w), dtype=np.uint8)
        output[strong] = 255

        queue: deque[Tuple[int, int]] = deque()
        rows, cols = np.where(strong)
        for r, c in zip(rows.tolist(), cols.tolist()):
            queue.append((int(r), int(c)))

        weak_copy = weak.copy()
        while queue:
            r, c = queue.popleft()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and weak_copy[nr, nc]:
                        output[nr, nc] = 255
                        weak_copy[nr, nc] = False
                        queue.append((nr, nc))

        logger.info("Canny: %d edge pixels found", int((output == 255).sum()))
        return output

    @staticmethod
    def overlay_edges(
        color_img: np.ndarray,
        edges: np.ndarray,
        color: Tuple[int, int, int] = (0, 255, 255),
    ) -> np.ndarray:
        """Colour edge pixels in color_img. Returns modified copy"""
        overlay = color_img.copy()
        overlay[edges != 0] = color
        return overlay
