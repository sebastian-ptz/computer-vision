"""
matches.py - SSD-based stereo correspondence matching and visualisation
"""

import logging
from typing import List, Tuple

import cv2
import numpy as np

logger = logging.getLogger("vision.matches")

# Max y-difference between left/right keypoint (epipolar constraint for rectified pairs)
_EPIPOLAR_Y_TOLERANCE = 2


class Matches:

    @staticmethod
    def find_machtes(
        left_gray: np.ndarray,
        right_gray: np.ndarray,
        keypoints_left: np.ndarray,
        keypoints_right: np.ndarray,
        window_size: int = 11,
        search_range: int = 50,
    ) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """Find best match in right image for each left keypoint via SSD

        SSD = sum((left_patch - right_patch)^2)  — minimised over right candidates

        Args:
            left_gray, right_gray   : Grayscale images (H, W) uint8
            keypoints_left/right    : (N/M, 2) float32 (x, y) positions
            window_size             : Square patch side length in pixels
            search_range            : Unused — kept for API compatibility

        Returns:
            List of ((x1, y1), (x2, y2)) correspondence pairs
        """
        half_window = window_size // 2
        height, width = left_gray.shape

        logger.debug(
            "find_matches: %d left x %d right keypoints  window=%d",
            len(keypoints_left), len(keypoints_right), window_size,
        )

        matches: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []

        for pt1 in keypoints_left:
            x1, y1 = int(round(float(pt1[0]))), int(round(float(pt1[1])))

            # Skip if patch extends outside image bounds
            if (x1 - half_window < 0 or x1 + half_window >= width
                    or y1 - half_window < 0 or y1 + half_window >= height):
                continue

            patch_left = left_gray[
                y1 - half_window : y1 + half_window + 1,
                x1 - half_window : x1 + half_window + 1,
            ]

            best_score = float("inf")
            best_pt2   = None

            for pt2 in keypoints_right:
                x2, y2 = int(round(float(pt2[0]))), int(round(float(pt2[1])))

                # Epipolar constraint: |y2 - y1| <= tolerance
                if abs(y2 - y1) > _EPIPOLAR_Y_TOLERANCE:
                    continue
                if x2 - half_window < 0 or x2 + half_window >= width:
                    continue

                patch_right = right_gray[
                    y2 - half_window : y2 + half_window + 1,
                    x2 - half_window : x2 + half_window + 1,
                ]

                if patch_left.shape != patch_right.shape:
                    continue

                # SSD = sum((left - right)^2)
                ssd = float(np.sum(
                    (patch_left.astype(np.float32) - patch_right.astype(np.float32)) ** 2
                ))
                if ssd < best_score:
                    best_score = ssd
                    best_pt2   = (x2, y2)

            if best_pt2 is not None:
                matches.append(((x1, y1), best_pt2))

        logger.info("find_matches: %d matches found", len(matches))
        return matches

    @staticmethod
    def remove_extrema(
        matches: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    ) -> Tuple[
        List[Tuple[Tuple[int, int], Tuple[int, int]]],
        List[Tuple[Tuple[int, int], Tuple[int, int]]],
    ]:
        """Remove disparity outliers using the IQR method

        d = x_right - x_left
        lower = Q1 - 1.5 * IQR,  upper = Q3 + 1.5 * IQR

        Returns:
            filtered, extrema
        """
        if len(matches) < 4:
            logger.info("remove_extrema: too few matches (%d) for IQR", len(matches))
            return matches, []

        # d = x2 - x1 for each match
        disparities = np.array(
            [float(x2) - float(x1) for (x1, _y1), (x2, _y2) in matches],
            dtype=np.float32,
        )

        q1    = float(np.percentile(disparities, 25))
        q3    = float(np.percentile(disparities, 75))
        iqr   = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        filtered: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        extrema:  List[Tuple[Tuple[int, int], Tuple[int, int]]] = []

        for match, d in zip(matches, disparities.tolist()):
            if lower <= d <= upper:
                filtered.append(match)
            else:
                extrema.append(match)

        logger.info(
            "remove_extrema: kept=%d  removed=%d  IQR fence=[%.1f, %.1f]",
            len(filtered), len(extrema), lower, upper,
        )
        return filtered, extrema

    @staticmethod
    def add_extrema(
        matches: List[Tuple[Tuple[int, int], Tuple[int, int]]],
        extrema: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    ) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """Re-add previously removed extrema to the match list"""
        return matches + extrema

    @staticmethod
    def draw_matches(
        img_left: np.ndarray,
        img_right: np.ndarray,
        matches: List[Tuple[Tuple[int, int], Tuple[int, int]]],
        line_color: Tuple[int, int, int] = (0, 200, 200),
        alpha: float = 0.5,
    ) -> np.ndarray:
        """Draw correspondence lines between both images side by side

        Alpha blending: result = alpha * overlay + (1 - alpha) * base

        Returns:
            Combined BGR image with correspondence lines
        """
        height      = max(img_left.shape[0], img_right.shape[0])
        left_width  = img_left.shape[1]
        right_width = img_right.shape[1]

        # Place both images on a single canvas
        vis = np.zeros((height, left_width + right_width, 3), dtype=np.uint8)
        vis[: img_left.shape[0],  :left_width] = img_left
        vis[: img_right.shape[0], left_width:] = img_right

        # Draw lines on overlay, then alpha-blend onto canvas
        overlay = vis.copy()
        for (x1, y1), (x2, y2) in matches:
            cv2.line(overlay, (x1, y1), (x2 + left_width, y2), line_color, 1)

        return cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0)
