"""
matches.py - SSD-based stereo correspondence matching and visualisation.

Algorithm (self-implemented):
- For each keypoint in the left image, search the right image for the best
  matching patch using Sum of Squared Differences (SSD) as the similarity metric.
- The epipolar constraint (y_left ≈ y_right) is used to limit the search space.
- remove_extrema filters outlier matches using the Interquartile Range (IQR) method
  applied to the disparity values.

draw_matches uses cv2 for line drawing and alpha blending.
"""

import logging
from typing import List, Tuple

import cv2
import numpy as np

logger = logging.getLogger("vision.matches")

# Maximum allowed difference in y-coordinates between a left and right keypoint.
# For a rectified stereo pair, corresponding points lie on the same epipolar line,
# so their y-coordinates should be (almost) identical.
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
        """Find the best matching keypoint in the right image for each keypoint in the left image.

        Uses the Sum of Squared Differences (SSD) over a local patch window as the
        similarity measure.  Only keypoints on (approximately) the same horizontal
        line are compared (epipolar constraint for rectified stereo pairs).

        Formula (SSD):
            SSD = sum over (u, v) in window: (left_patch[u,v] - right_patch[u,v])^2
            The right keypoint with the smallest SSD is the best match.

        Args:
            left_gray       : Grayscale left image (H, W) uint8.
            right_gray      : Grayscale right image (H, W) uint8.
            keypoints_left  : (N, 2) float32 array of (x, y) positions in the left image.
            keypoints_right : (M, 2) float32 array of (x, y) positions in the right image.
            window_size     : Side length of the square comparison patch in pixels.
            search_range    : (unused — kept for API compatibility)

        Returns:
            List of ((x1, y1), (x2, y2)) tuples — one pair per found correspondence.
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

            # Skip keypoints whose patch window would extend outside the image
            if (x1 - half_window < 0 or x1 + half_window >= width
                    or y1 - half_window < 0 or y1 + half_window >= height):
                continue

            # Extract the reference patch from the left image
            patch_left = left_gray[
                y1 - half_window : y1 + half_window + 1,
                x1 - half_window : x1 + half_window + 1,
            ]

            best_score = float("inf")
            best_pt2   = None

            for pt2 in keypoints_right:
                x2, y2 = int(round(float(pt2[0]))), int(round(float(pt2[1])))

                # Epipolar constraint: only compare points on the same image row
                if abs(y2 - y1) > _EPIPOLAR_Y_TOLERANCE:
                    continue
                # Skip if the patch window is out of bounds in the right image
                if x2 - half_window < 0 or x2 + half_window >= width:
                    continue

                # Extract the candidate patch from the right image
                patch_right = right_gray[
                    y2 - half_window : y2 + half_window + 1,
                    x2 - half_window : x2 + half_window + 1,
                ]

                if patch_left.shape != patch_right.shape:
                    continue

                # Compute SSD: sum of squared pixel differences
                # Formula: SSD = sum((left - right)^2)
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
        """Remove disparity outliers using the Interquartile Range (IQR) method.

        Disparity is defined as:  d = x_right - x_left

        For a rectified stereo pair all true matches should have similar disparity.
        Matches whose disparity falls outside the interval
            [Q1 - 1.5 * IQR,  Q3 + 1.5 * IQR]
        are considered extrema (outliers) and removed.

        Formula:
            IQR   = Q3 - Q1              (interquartile range)
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

        Returns:
            filtered : List of matches within the IQR fence.
            extrema  : List of matches outside the IQR fence (outliers).
        """
        if len(matches) < 4:
            logger.info("remove_extrema: too few matches (%d) for IQR", len(matches))
            return matches, []

        # Compute disparity for every match: d = x2 - x1
        disparities = np.array(
            [float(x2) - float(x1) for (x1, _y1), (x2, _y2) in matches],
            dtype=np.float32,
        )

        q1 = float(np.percentile(disparities, 25))
        q3 = float(np.percentile(disparities, 75))
        iqr   = q3 - q1
        lower = q1 - 1.5 * iqr   # lower fence
        upper = q3 + 1.5 * iqr   # upper fence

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
        """Re-add previously removed extrema back into the match list.

        Args:
            matches : Current (filtered) list of matches.
            extrema : Outlier matches that were removed by remove_extrema.

        Returns:
            Combined list of all matches.
        """
        return matches + extrema

    @staticmethod
    def draw_matches(
        img_left: np.ndarray,
        img_right: np.ndarray,
        matches: List[Tuple[Tuple[int, int], Tuple[int, int]]],
        line_color: Tuple[int, int, int] = (0, 200, 200),
        alpha: float = 0.5,
    ) -> np.ndarray:
        """Visualise correspondences by drawing lines between matched keypoints.

        Both images are placed side by side.  For each match a line is drawn from
        (x1, y1) in the left half to (x2 + left_width, y2) in the right half.
        The lines are blended onto the image using the given alpha value.

        Formula (alpha blending):
            result = alpha * overlay + (1 - alpha) * base

        Args:
            img_left   : Left BGR image.
            img_right  : Right BGR image.
            matches    : List of ((x1, y1), (x2, y2)) correspondence pairs.
            line_color : BGR colour for the connecting lines.
            alpha      : Line opacity  (0 = invisible, 1 = fully opaque).

        Returns:
            Side-by-side BGR image with correspondence lines drawn.
        """
        height     = max(img_left.shape[0], img_right.shape[0])
        left_width = img_left.shape[1]
        right_width = img_right.shape[1]

        # Create the combined canvas and place both images
        vis = np.zeros((height, left_width + right_width, 3), dtype=np.uint8)
        vis[: img_left.shape[0],  :left_width] = img_left
        vis[: img_right.shape[0], left_width:] = img_right

        # Draw all lines onto a separate overlay image
        overlay = vis.copy()
        for (x1, y1), (x2, y2) in matches:
            # x2 is shifted by left_width to place it in the right half of the canvas
            cv2.line(overlay, (x1, y1), (x2 + left_width, y2), line_color, 1)

        # Blend: result = alpha * overlay + (1 - alpha) * vis
        vis = cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0)
        return vis
