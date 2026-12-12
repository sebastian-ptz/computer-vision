"""
fundamental.py - Fundamental matrix estimation and epipolar line visualisation

F satisfies the epipolar constraint:  x2^T @ F @ x1 = 0

Tasks:
  3 - Relaxation:        Remove outlier matches via disparity-consistency voting
  4 - Normalised DLT:    Estimate F from >= 8 correspondences
  5 - RANSAC+Bucketing:  Robustly estimate F with spatially distributed samples
  6 - Recompute F:       Re-estimate F from all RANSAC inliers
  7 - Visualisation:     Draw epipolar lines and correspondences
"""

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("vision.fundamental")

# Drawing colours (BGR)
_INLIER_COLOR  = (0, 255, 0)    # green  — inliers
_OUTLIER_COLOR = (0, 0, 255)    # red    — outliers
_LINE_COLOR    = (0, 165, 255)  # orange — epipolar lines

# Type alias: list of matched point pairs ((x1,y1), (x2,y2))
MatchList = List[Tuple[Tuple[int, int], Tuple[int, int]]]


class Fundamental:
    # Task 3: Relaxation
    @staticmethod
    def relaxation(
        matches: MatchList,
        dy_window: int = 20,
        d_tol: float = 5.0,
    ) -> Tuple[MatchList, MatchList]:
        """Remove outlier matches via disparity-consistency relaxation (Task 3)

        Each match votes for neighbours with similar disparity (d = x_right - x_left)
        within dy_window rows. Matches below the 25th-percentile vote count are outliers

        Args:
            matches   : List of ((x1,y1),(x2,y2)) pairs
            dy_window : Max vertical distance (px) between supporting matches
            d_tol     : Max disparity difference (px) to count as consistent

        Returns:
            inliers, outliers
        """
        n = len(matches)
        if n < 4:
            logger.info("Relaxation: too few matches (%d), skipped", n)
            return matches, []

        pts1 = np.array([m[0] for m in matches], dtype=np.float32)
        pts2 = np.array([m[1] for m in matches], dtype=np.float32)

        disparities = pts2[:, 0] - pts1[:, 0]
        y_coords    = pts1[:, 1]

        # Pairwise vertical distance and disparity difference (N x N)
        dy  = np.abs(y_coords[:, None] - y_coords[None, :])
        dd  = np.abs(disparities[:, None] - disparities[None, :])
        eye = np.eye(n, dtype=bool)

        votes     = ((dy <= dy_window) & (dd <= d_tol) & ~eye).sum(axis=1)
        threshold = max(1, int(np.percentile(votes, 25)))
        logger.debug(
            "Relaxation: votes range [%d, %d]  threshold=%d",
            int(votes.min()), int(votes.max()), threshold,
        )

        inliers:  MatchList = []
        outliers: MatchList = []
        for i, match in enumerate(matches):
            if votes[i] >= threshold:
                inliers.append(match)
            else:
                outliers.append(match)

        logger.info(
            "Relaxation: inliers=%d  outliers=%d  (threshold=%d)",
            len(inliers), len(outliers), threshold,
        )
        return inliers, outliers

    # Task 4 & 6: Normalised DLT
    @staticmethod
    def compute_F_normalized_dlt(
        pts1: np.ndarray,
        pts2: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Estimate F using the normalised 8-point DLT algorithm (Tasks 4 & 6)

        Steps:
          1. Normalise both point sets (centroid → origin, mean dist → sqrt(2))
          2. Build design matrix A (N×9) from the epipolar constraint x2^T F x1 = 0
          3. Solve A f = 0 via SVD; f = last row of V^T
          4. Enforce rank-2 by zeroing the smallest singular value of F
          5. Denormalise: F = T2^T @ F_norm @ T1

        Args:
            pts1 : (N, 2) left-image coordinates
            pts2 : (N, 2) right-image coordinates

        Returns:
            (3, 3) fundamental matrix, or None if fewer than 8 points
        """
        n = len(pts1)
        if n < 8:
            logger.warning("compute_F_normalized_dlt: need >= 8 points, got %d", n)
            return None

        pts1 = np.asarray(pts1, dtype=np.float64)
        pts2 = np.asarray(pts2, dtype=np.float64)

        def _normalize(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            """Translate centroid to origin, scale mean distance to sqrt(2). Returns (pts_norm, T)"""
            centroid  = pts.mean(axis=0)
            centered  = pts - centroid
            mean_dist = np.sqrt((centered ** 2).sum(axis=1)).mean()
            if mean_dist < 1e-10:
                mean_dist = 1.0
            scale = np.sqrt(2.0) / mean_dist
            T = np.array([
                [scale, 0,     -scale * centroid[0]],
                [0,     scale, -scale * centroid[1]],
                [0,     0,      1.0                ],
            ])
            pts_h    = np.column_stack([pts, np.ones(len(pts))])
            pts_norm = (T @ pts_h.T).T[:, :2]
            return pts_norm, T

        p1n, T1 = _normalize(pts1)
        p2n, T2 = _normalize(pts2)

        # Build design matrix A (N×9): [x2*x1, x2*y1, x2, y2*x1, y2*y1, y2, x1, y1, 1]
        x1, y1 = p1n[:, 0], p1n[:, 1]
        x2, y2 = p2n[:, 0], p2n[:, 1]
        ones = np.ones(n)
        A = np.column_stack([
            x2 * x1, x2 * y1, x2,
            y2 * x1, y2 * y1, y2,
            x1,      y1,      ones,
        ])

        # Solve A f = 0: f = last row of V^T (smallest singular value)
        _, _, Vt = np.linalg.svd(A)
        F = Vt[-1].reshape(3, 3)

        # Enforce rank-2: zero out smallest singular value
        U, S, Vt2 = np.linalg.svd(F)
        logger.debug("compute_F_normalized_dlt: singular values before rank-2 enforcement: %s", S)
        S[-1] = 0.0
        F = U @ np.diag(S) @ Vt2

        # Denormalise: F_original = T2^T @ F_norm @ T1
        F = T2.T @ F @ T1

        max_val = np.abs(F).max()
        if max_val > 1e-10:
            F = F / max_val

        logger.debug("compute_F_normalized_dlt: F =\n%s", F)
        return F

    # Helper: Sampson distance
    @staticmethod
    def sampson_distances(
        F: np.ndarray,
        pts1_h: np.ndarray,
        pts2_h: np.ndarray,
    ) -> np.ndarray:
        """Compute Sampson distance for N correspondences

        Measures how well each pair (x1, x2) satisfies x2^T F x1 = 0
        Used as the inlier metric in RANSAC

            d = (x2^T F x1)^2 / ( ||Fx1||_xy^2 + ||F^T x2||_xy^2 )

        Args:
            F      : (3, 3) fundamental matrix
            pts1_h : (N, 3) homogeneous left-image points
            pts2_h : (N, 3) homogeneous right-image points

        Returns:
            (N,) Sampson distances
        """
        Fp1  = (F   @ pts1_h.T).T    # epipolar lines in right image
        Ftp2 = (F.T @ pts2_h.T).T    # epipolar lines in left image

        numerator   = (pts2_h * Fp1).sum(axis=1) ** 2
        denominator = (
            Fp1[:, 0] ** 2 + Fp1[:, 1] ** 2
            + Ftp2[:, 0] ** 2 + Ftp2[:, 1] ** 2
        )
        return numerator / np.maximum(denominator, 1e-10)

    # Task 5 & 6: RANSAC with Bucketing
    @staticmethod
    def ransac_with_bucketing(
        matches: MatchList,
        img_width: int,
        img_height: int,
        n_iter: int = 200,
        threshold: float = 2.0,
        n_buckets_x: int = 4,
        n_buckets_y: int = 4,
    ) -> Tuple[Optional[np.ndarray], MatchList, MatchList]:
        """Robustly estimate F using RANSAC with spatial bucketing (Tasks 5 & 6)

        The image is divided into an n_buckets_x × n_buckets_y grid. Each RANSAC
        iteration samples one match per occupied cell, ensuring spatial coverage

        Loop (n_iter times):
          1. Sample one match per bucket (pad to >= 8 if needed)
          2. Estimate F via normalised DLT
          3. Count inliers: matches with Sampson distance < threshold^2
          4. Keep the F with the most inliers

        After the loop, refit F from all inliers (Task 6)

        Args:
            matches     : ((x1,y1),(x2,y2)) correspondences
            img_width   : Image width in pixels
            img_height  : Image height in pixels
            n_iter      : RANSAC iterations
            threshold   : Inlier threshold in pixels (Sampson distance < threshold^2)
            n_buckets_x : Grid columns for bucketing
            n_buckets_y : Grid rows for bucketing

        Returns:
            F_matrix, inlier_matches, outlier_matches
        """
        n = len(matches)
        if n < 8:
            logger.warning("RANSAC: too few matches (%d), need at least 8", n)
            return None, matches, []

        pts1 = np.array([m[0] for m in matches], dtype=np.float64)
        pts2 = np.array([m[1] for m in matches], dtype=np.float64)

        ones   = np.ones((n, 1))
        pts1_h = np.hstack([pts1, ones])
        pts2_h = np.hstack([pts2, ones])

        # Assign each match to a grid bucket based on its left-image position
        bucket_w = max(1, img_width  // n_buckets_x)
        bucket_h = max(1, img_height // n_buckets_y)
        buckets: dict[Tuple[int, int], List[int]] = {}
        for i, (x, y) in enumerate(pts1):
            bx  = min(int(x // bucket_w), n_buckets_x - 1)
            by  = min(int(y // bucket_h), n_buckets_y - 1)
            key = (bx, by)
            if key not in buckets:
                buckets[key] = []
            buckets[key].append(i)

        logger.debug("RANSAC: %d matches distributed across %d buckets", n, len(buckets))

        rng        = np.random.default_rng(42)
        best_count = 0
        best_mask: Optional[np.ndarray] = None
        best_F:    Optional[np.ndarray] = None
        thr_sq = threshold ** 2

        for iteration in range(n_iter):

            # Sample one match per bucket; pad to 8 if needed
            sample_idx: List[int] = [int(rng.choice(idx_list)) for idx_list in buckets.values()]
            if len(sample_idx) < 8:
                extra = rng.choice(n, size=8 - len(sample_idx), replace=False)
                sample_idx.extend(extra.tolist())
            sample_idx = list(set(sample_idx))

            F_cand = Fundamental.compute_F_normalized_dlt(
                pts1[sample_idx], pts2[sample_idx]
            )
            if F_cand is None:
                continue

            dists       = Fundamental.sampson_distances(F_cand, pts1_h, pts2_h)
            inlier_mask = dists < thr_sq
            count       = int(inlier_mask.sum())

            if count > best_count:
                best_count = count
                best_mask  = inlier_mask
                best_F     = F_cand
                logger.debug(
                    "RANSAC iter %d: new best — %d inliers (%.1f%%)",
                    iteration, count, 100.0 * count / n,
                )

        logger.info(
            "RANSAC: finished %d iterations  best inliers=%d/%d (%.1f%%)",
            n_iter, best_count, n, 100.0 * best_count / n,
        )

        if best_mask is None:
            logger.warning("RANSAC: failed to estimate a valid fundamental matrix F")
            return None, matches, []

        inlier_idx  = np.where(best_mask)[0]
        outlier_idx = np.where(~best_mask)[0]

        # Task 6: refit F from all inliers for a more stable least-squares solution
        if len(inlier_idx) >= 8:
            F_final = Fundamental.compute_F_normalized_dlt(
                pts1[inlier_idx], pts2[inlier_idx]
            )
            if F_final is None:
                F_final = best_F
            logger.info(
                "RANSAC: F recomputed from all %d inliers (Task 6)", len(inlier_idx),
            )
        else:
            F_final = best_F
            logger.warning(
                "RANSAC: too few inliers to refit F (%d), keeping RANSAC result",
                len(inlier_idx),
            )

        inlier_matches  = [matches[i] for i in inlier_idx]
        outlier_matches = [matches[i] for i in outlier_idx]
        return F_final, inlier_matches, outlier_matches

    # Task 7: Epipolar line visualisation
    @staticmethod
    def draw_epipolar_lines(
        img_left: np.ndarray,
        img_right: np.ndarray,
        F: np.ndarray,
        inliers: MatchList,
        outliers: Optional[MatchList] = None,
        max_lines: int = 50,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Draw epipolar lines and keypoints in both images (Task 7)

        For each inlier (x1,y1) <-> (x2,y2):
          - Right image epipolar line: l2 = F @ [x1, y1, 1]^T
          - Left  image epipolar line: l1 = F^T @ [x2, y2, 1]^T
        Inliers → green crosses, outliers → red crosses

        Args:
            img_left  : Left BGR image
            img_right : Right BGR image
            F         : (3, 3) fundamental matrix
            inliers   : Inlier matches (up to max_lines lines drawn)
            outliers  : Optional outlier matches (keypoints only)
            max_lines : Max number of epipolar lines to draw

        Returns:
            annotated_left, annotated_right
        """
        h_l, w_l = img_left.shape[:2]
        h_r, w_r = img_right.shape[:2]

        out_left  = img_left.copy()
        out_right = img_right.copy()

        radius     = 4
        draw_count = min(len(inliers), max_lines)
        logger.info(
            "draw_epipolar_lines: %d inliers, drawing %d epipolar lines",
            len(inliers), draw_count,
        )

        for (x1, y1), (x2, y2) in inliers[:draw_count]:

            # Epipolar line in right image: l2 = F @ x1_h
            p1_h = np.array([float(x1), float(y1), 1.0])
            l2   = F @ p1_h
            _draw_epipolar_line(out_right, l2, w_r, h_r)

            # Epipolar line in left image: l1 = F^T @ x2_h
            p2_h = np.array([float(x2), float(y2), 1.0])
            l1   = F.T @ p2_h
            _draw_epipolar_line(out_left, l1, w_l, h_l)

            cv2.line(out_left,  (x1 - radius, y1), (x1 + radius, y1), _INLIER_COLOR, 2)
            cv2.line(out_left,  (x1, y1 - radius), (x1, y1 + radius), _INLIER_COLOR, 2)
            cv2.line(out_right, (x2 - radius, y2), (x2 + radius, y2), _INLIER_COLOR, 2)
            cv2.line(out_right, (x2, y2 - radius), (x2, y2 + radius), _INLIER_COLOR, 2)

        if outliers:
            for (x1, y1), (x2, y2) in outliers:
                cv2.line(out_left,  (x1 - radius, y1), (x1 + radius, y1), _OUTLIER_COLOR, 1)
                cv2.line(out_left,  (x1, y1 - radius), (x1, y1 + radius), _OUTLIER_COLOR, 1)
                cv2.line(out_right, (x2 - radius, y2), (x2 + radius, y2), _OUTLIER_COLOR, 1)
                cv2.line(out_right, (x2, y2 - radius), (x2, y2 + radius), _OUTLIER_COLOR, 1)

        return out_left, out_right


# Module-internal helper
def _draw_epipolar_line(
    img: np.ndarray,
    line: np.ndarray,
    width: int,
    height: int,
) -> None:
    """Draw a homogeneous line [a, b, c] (a*x + b*y + c = 0) across the image

    Computes y at x=0 and x=width-1. For near-vertical lines (b≈0), computes x=-c/a instead
    """
    a, b, c = float(line[0]), float(line[1]), float(line[2])

    if abs(b) < 1e-10:
        if abs(a) < 1e-10:
            return  # degenerate line
        x = int(round(-c / a))
        cv2.line(img, (x, 0), (x, height - 1), _LINE_COLOR, 1)
    else:
        y0 = int(round(-(a * 0           + c) / b))
        y1 = int(round(-(a * (width - 1) + c) / b))
        cv2.line(img, (0, y0), (width - 1, y1), _LINE_COLOR, 1)
