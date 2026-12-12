"""
features.py - Shi-Tomasi corner detector (pure NumPy implementation)

Steps: Sobel gradients → structure tensor → min eigenvalue → threshold → NMS
"""

import logging
from typing import Tuple

import cv2
import numpy as np

logger = logging.getLogger("vision.features")


# Sobel kernels: Kx = horizontal gradient, Ky = Kx.T = vertical gradient
#   [-1  0  1]
#   [-2  0  2]
#   [-1  0  1]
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


class Features:

    @staticmethod
    def load_color_gray(path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load image, return (BGR, grayscale)"""
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Image not found: {path}")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img, gray

    @staticmethod
    def detect_features(
        gray: np.ndarray,
        max_corners: int = 500,
        quality: float = 0.01,
        min_dist: int = 8,
    ) -> np.ndarray:
        """Detect corners using the Shi-Tomasi criterion (min eigenvalue of structure tensor)

        Returns (N, 2) float32 array of (x, y) corner positions

        Args:
            gray        : Grayscale input (H, W) uint8
            max_corners : Max corners to return
            quality     : Threshold = quality * max(score)
            min_dist    : Min Euclidean distance between corners (pixels)
        """
        gray_f = gray.astype(np.float64)

        # Step 1: Sobel gradients  Gx, Gy
        gx = _convolve2d(gray_f, _KX)
        gy = _convolve2d(gray_f, _KY)

        # Step 2: Structure tensor components, smoothed with 3x3 box filter
        #   M = | Sxx  Sxy |   Sxx=sum(Gx^2), Syy=sum(Gy^2), Sxy=sum(Gx*Gy)
        #       | Sxy  Syy |
        box = np.ones((3, 3), dtype=np.float64) / 9.0
        sxx = _convolve2d(gx * gx, box)
        syy = _convolve2d(gy * gy, box)
        sxy = _convolve2d(gx * gy, box)

        # Step 3: Shi-Tomasi score
        # lambda_min = (Sxx+Syy)/2 - sqrt(((Sxx-Syy)/2)^2 + Sxy^2)
        half_trace   = (sxx + syy) / 2.0
        discriminant = np.sqrt(np.maximum(((sxx - syy) / 2.0) ** 2 + sxy ** 2, 0.0))
        score = half_trace - discriminant

        # Step 4: Threshold at quality * max(score)
        score_max = float(score.max())
        threshold = score_max * quality
        logger.debug(
            "Shi-Tomasi: score_max=%.1f  threshold=%.1f  quality=%.4f",
            score_max, threshold, quality,
        )

        # Step 5: Collect candidates above threshold
        candidates = np.argwhere(score >= threshold)
        if len(candidates) == 0:
            logger.info("Shi-Tomasi: no candidates found")
            return np.empty((0, 2), dtype=np.float32)

        cand_scores = score[candidates[:, 0], candidates[:, 1]]
        candidates  = candidates[np.argsort(cand_scores)[::-1]]
        logger.debug("Shi-Tomasi: %d candidates before NMS", len(candidates))

        # Step 6: NMS — greedily accept best candidate, reject neighbours within min_dist
        # d^2 = dr^2 + dc^2 < min_dist^2
        selected: list[np.ndarray] = []
        min_dist_sq = float(min_dist) ** 2

        for rc in candidates:
            if len(selected) >= max_corners:
                break
            r, c = int(rc[0]), int(rc[1])
            too_close = any(
                (float(r) - s[0]) ** 2 + (float(c) - s[1]) ** 2 < min_dist_sq
                for s in selected
            )
            if not too_close:
                selected.append(np.array([float(r), float(c)]))

        logger.info(
            "Shi-Tomasi: %d corners found (from %d candidates, max_corners=%d)",
            len(selected), len(candidates), max_corners,
        )

        if not selected:
            return np.empty((0, 2), dtype=np.float32)

        # Step 7: Convert (row, col) → (x=col, y=row)
        pts = np.array(selected, dtype=np.float32)
        return pts[:, ::-1].copy()

    @staticmethod
    def draw_freatures_crosses(
        color_img: np.ndarray,
        points: np.ndarray,
        radius: int = 3,
        color: Tuple[int, int, int] = (0, 255, 255),
    ) -> np.ndarray:
        """Draw a cross at each feature position. Returns modified copy"""
        out = color_img.copy()
        if points is None or len(points) == 0:
            return out

        for point in points:
            x, y = int(round(float(point[0]))), int(round(float(point[1])))
            cv2.line(out, (x - radius, y), (x + radius, y), color, 1)
            cv2.line(out, (x, y - radius), (x, y + radius), color, 1)

        return out

    @staticmethod
    def resize_keep_aspect(img: np.ndarray, max_width: int, max_heigth: int) -> np.ndarray:
        """Resize to fit within (max_width, max_height), preserving aspect ratio

        scale = min(max_width / width, max_height / height)
        """
        heigth, width = img.shape[:2]
        scale = min(max_width / width, max_heigth / heigth)
        if scale >= 1.0:
            return img.copy()
        return cv2.resize(
            img,
            (int(width * scale), int(heigth * scale)),
            interpolation=cv2.INTER_AREA,
        )
