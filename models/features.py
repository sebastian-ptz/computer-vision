"""
features.py - Shi-Tomasi corner detector (pure NumPy implementation).

Algorithm steps:
1. Compute Sobel gradients Gx and Gy to measure intensity changes in x and y direction.
2. Build the structure tensor per pixel and smooth it with a box filter.
3. Compute the Shi-Tomasi corner response (minimum eigenvalue of the structure tensor).
4. Apply a quality threshold to keep only strong corners.
5. Sort candidates by score and apply non-maximum suppression (NMS) with min distance.
6. Return the final corner positions as (x, y) float32 array.

Helper functions (load, draw, resize) use cv2.
"""

import logging
from typing import Tuple

import cv2
import numpy as np

logger = logging.getLogger("vision.features")


# ---------------------------------------------------------------------------
# Sobel filter kernels for gradient computation
#
# Kx detects horizontal edges (gradient in x-direction):
#   [-1  0  1]
#   [-2  0  2]
#   [-1  0  1]
#
# Ky = Kx.T detects vertical edges (gradient in y-direction).
# ---------------------------------------------------------------------------
_KX = np.array([[-1, 0, 1],
                [-2, 0, 2],
                [-1, 0, 1]], dtype=np.float64)
_KY = _KX.T


def _convolve2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply a 2D convolution to an image using a sliding window view.

    Uses reflect padding so border pixels are handled without shrinking the output.
    The result has the same spatial dimensions as the input.

    Formula:
        output[i, j] = sum over (m, n): img[i+m, j+n] * kernel[m, n]
    """
    from numpy.lib.stride_tricks import sliding_window_view
    img_f = img.astype(np.float64)
    kh, kw = kernel.shape
    # Pad so that every output pixel has a full kernel neighbourhood
    padded = np.pad(img_f, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode="reflect")
    # windows shape: (H, W, kh, kw) — one patch per output pixel
    windows = sliding_window_view(padded, (kh, kw))
    return (windows * kernel).sum(axis=(-2, -1))


class Features:

    @staticmethod
    def load_color_gray(path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load an image from disk and return both the color (BGR) and grayscale version.

        Returns:
            color_img : (H, W, 3) uint8 BGR array
            gray_img  : (H, W)    uint8 grayscale array
        """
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
        """Detect corners using the Shi-Tomasi criterion (minimum eigenvalue detector).

        Returns an (N, 2) float32 array of (x, y) corner coordinates.

        Algorithm steps:
        1. Matrix for each pixel in the gray image that describes the structure of the gradients.
        2. For each image region, compute a value that indicates how "corner-like" it is (Shi-Tomasi).
        3. Collect all pixels with a value above a threshold (qualityLevel).
        4. The best corners are selected, maintaining a minimum distance between them.
        5. The coordinates of these corners are returned as the result.

        Args:
            gray        : Grayscale input image (H, W) uint8.
            max_corners : Maximum number of corners to return.
            quality     : Fraction of the best corner score used as threshold (e.g. 0.01 = 1%).
            min_dist    : Minimum Euclidean pixel distance between returned corners.
        """
        gray_f = gray.astype(np.float64)

        # ------------------------------------------------------------------
        # Step 1: Compute image gradients with Sobel filters
        #   Gx = image convolved with Kx  →  horizontal gradient
        #   Gy = image convolved with Ky  →  vertical gradient
        # ------------------------------------------------------------------
        gx = _convolve2d(gray_f, _KX)
        gy = _convolve2d(gray_f, _KY)

        # ------------------------------------------------------------------
        # Step 2: Build the structure tensor components and smooth with a 3x3 box filter.
        #
        # The structure tensor M at each pixel is:
        #   M = | Sxx  Sxy |   where Sxx = sum(Gx^2),
        #       | Sxy  Syy |         Syy = sum(Gy^2),
        #                            Sxy = sum(Gx*Gy)
        # (sums are taken over a local neighbourhood via the box filter)
        # ------------------------------------------------------------------
        ixx = gx * gx   # Gx^2
        iyy = gy * gy   # Gy^2
        ixy = gx * gy   # Gx * Gy

        # 3x3 box filter = average over a 3x3 neighbourhood (uniform weights 1/9)
        box = np.ones((3, 3), dtype=np.float64) / 9.0
        sxx = _convolve2d(ixx, box)
        syy = _convolve2d(iyy, box)
        sxy = _convolve2d(ixy, box)

        # ------------------------------------------------------------------
        # Step 3: Compute the Shi-Tomasi corner response score.
        #
        # The two eigenvalues of M are:
        #   lambda_1,2 = (Sxx + Syy) / 2  ±  sqrt( ((Sxx - Syy) / 2)^2 + Sxy^2 )
        #
        # Shi-Tomasi uses the minimum eigenvalue as the corner score:
        #   score = lambda_min = half_trace - discriminant
        #
        # A large minimum eigenvalue means the region has strong gradients in
        # ALL directions → corner.
        # ------------------------------------------------------------------
        half_trace   = (sxx + syy) / 2.0
        # discriminant = sqrt( ((Sxx - Syy) / 2)^2 + Sxy^2 )
        discriminant = np.sqrt(np.maximum(((sxx - syy) / 2.0) ** 2 + sxy ** 2, 0.0))
        score = half_trace - discriminant  # = lambda_min

        # ------------------------------------------------------------------
        # Step 4: Threshold — keep only pixels whose score exceeds
        #         quality * max(score) across the whole image.
        # ------------------------------------------------------------------
        score_max = float(score.max())
        threshold = score_max * quality
        logger.debug(
            "Shi-Tomasi: score_max=%.1f  threshold=%.1f  quality=%.4f",
            score_max, threshold, quality,
        )

        # ------------------------------------------------------------------
        # Step 5: Collect all candidate pixels above the threshold,
        #         sorted by score descending (best corners first).
        # ------------------------------------------------------------------
        candidates = np.argwhere(score >= threshold)   # shape (N, 2): [row, col]
        if len(candidates) == 0:
            logger.info("Shi-Tomasi: no candidates found")
            return np.empty((0, 2), dtype=np.float32)

        cand_scores = score[candidates[:, 0], candidates[:, 1]]
        order = np.argsort(cand_scores)[::-1]   # descending
        candidates = candidates[order]
        logger.debug("Shi-Tomasi: %d candidates before NMS", len(candidates))

        # ------------------------------------------------------------------
        # Step 6: Non-maximum suppression (NMS) with minimum Euclidean distance.
        #
        # Greedily accept the highest-scoring candidate, then reject all
        # remaining candidates within min_dist pixels of it.
        #
        # Distance check:  d^2 = (r - s_r)^2 + (c - s_c)^2 < min_dist^2
        # (using squared distance avoids a sqrt per comparison)
        # ------------------------------------------------------------------
        selected: list[np.ndarray] = []
        min_dist_sq = float(min_dist) ** 2

        for rc in candidates:
            if len(selected) >= max_corners:
                break
            r, c = int(rc[0]), int(rc[1])
            # Check Euclidean distance to every already-selected corner
            too_close = False
            for s in selected:
                dr = float(r) - s[0]
                dc = float(c) - s[1]
                # Formula: d^2 = dr^2 + dc^2
                if dr * dr + dc * dc < min_dist_sq:
                    too_close = True
                    break
            if not too_close:
                selected.append(np.array([float(r), float(c)]))

        logger.info(
            "Shi-Tomasi: %d corners found (from %d candidates, max_corners=%d)",
            len(selected), len(candidates), max_corners,
        )

        if not selected:
            return np.empty((0, 2), dtype=np.float32)

        # ------------------------------------------------------------------
        # Step 7: Convert from (row, col) to (x, y) pixel coordinates.
        #   x = col  (horizontal, left→right)
        #   y = row  (vertical,   top→bottom)
        # ------------------------------------------------------------------
        pts = np.array(selected, dtype=np.float32)  # (N, 2) as [row, col]
        return pts[:, ::-1].copy()                   # (N, 2) as [x=col, y=row]

    @staticmethod
    def draw_freatures_crosses(
        color_img: np.ndarray,
        points: np.ndarray,
        radius: int = 3,
        color: Tuple[int, int, int] = (0, 255, 255),
    ) -> np.ndarray:
        """Draw a small cross (+) at each detected feature location.

        Args:
            color_img : BGR image to draw on (not modified in place).
            points    : (N, 2) array of (x, y) feature coordinates.
            radius    : Half-length of each cross arm in pixels.
            color     : BGR color tuple for the cross.

        Returns:
            Copy of color_img with crosses drawn.
        """
        out = color_img.copy()
        if points is None or len(points) == 0:
            return out

        for point in points:
            x, y = int(round(float(point[0]))), int(round(float(point[1])))
            # Horizontal arm: (x-radius, y) → (x+radius, y)
            cv2.line(out, (x - radius, y), (x + radius, y), color, 1)
            # Vertical arm:   (x, y-radius) → (x, y+radius)
            cv2.line(out, (x, y - radius), (x, y + radius), color, 1)

        return out

    @staticmethod
    def resize_keep_aspect(img: np.ndarray, max_width: int, max_heigth: int) -> np.ndarray:
        """Resize an image so that it fits within (max_width, max_height) while
        preserving the original aspect ratio.

        If the image already fits, a plain copy is returned unchanged.

        Formula:
            scale = min(max_width / width, max_height / height)
            new_size = (int(width * scale), int(height * scale))
        """
        heigth, width = img.shape[:2]
        # Scale factor that keeps both dimensions within the limits
        scale = min(max_width / width, max_heigth / heigth)
        if scale >= 1.0:
            return img.copy()
        scaled_width  = int(width  * scale)
        scaled_heigth = int(heigth * scale)
        return cv2.resize(img, (scaled_width, scaled_heigth), interpolation=cv2.INTER_AREA)
