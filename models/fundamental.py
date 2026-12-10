"""
fundamental.py - Fundamental matrix (F) estimation and epipolar line visualisation.

The fundamental matrix F is a 3x3 matrix that encodes the geometric relationship
between two camera views of the same scene (stereo pair).  For every true point
correspondence (x1 <-> x2) it satisfies the epipolar constraint:

    x2^T @ F @ x1 = 0          (both points in homogeneous coordinates)

This means: given a point x1 in the left image, F maps it to a line (the epipolar
line) in the right image on which the corresponding point x2 must lie.

Implements assignment tasks 3-7:
  Task 3 - Relaxation:        Remove outlier matches using disparity-consistency voting.
  Task 4 - Normalised DLT:    Estimate F from >= 8 point correspondences.
  Task 5 - RANSAC+Bucketing:  Robustly estimate F by sampling spatially distributed matches.
  Task 6 - Recompute F:       Re-estimate F from all inliers found by RANSAC.
  Task 7 - Visualisation:     Draw epipolar lines and point correspondences in both images.
"""

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("vision.fundamental")

# Drawing colours (BGR format, as used by cv2)
_INLIER_COLOR  = (0, 255, 0)    # green  — inlier keypoints (consistent with F)
_OUTLIER_COLOR = (0, 0, 255)    # red    — outlier keypoints (inconsistent with F)
_LINE_COLOR    = (0, 165, 255)  # orange — epipolar lines

# Type alias for a list of matched point pairs: ((x1,y1), (x2,y2))
MatchList = List[Tuple[Tuple[int, int], Tuple[int, int]]]


class Fundamental:

    # ------------------------------------------------------------------
    # Task 3: Relaxation
    # ------------------------------------------------------------------

    @staticmethod
    def relaxation(
        matches: MatchList,
        dy_window: int = 20,
        d_tol: float = 5.0,
    ) -> Tuple[MatchList, MatchList]:
        """Remove outlier matches using disparity-consistency relaxation (Task 3).

        Idea: for a rectified stereo pair, all true matches should have a similar
        disparity (horizontal shift between left and right image).  A match is
        considered reliable if many other nearby matches agree on a similar disparity.
        Matches with very few supporting neighbours are likely false matches (outliers).

        Disparity of a match:
            d = x_right - x_left
            (how far the point shifted horizontally from the left to the right image)

        Vote counting (vectorised N x N approach):
            dy[i, j] = |y_i - y_j|   — vertical distance between match i and match j
            dd[i, j] = |d_i - d_j|   — difference in disparity between match i and j
            votes[i] = number of matches j where:
                        dy[i, j] <= dy_window   (they are in the same horizontal band)
                        AND dd[i, j] <= d_tol   (they agree on a similar disparity)
                        AND i != j              (a match does not vote for itself)

        A match is kept as an inlier if:
            votes[i] >= 25th percentile of all vote counts

        Args:
            matches   : List of ((x1,y1),(x2,y2)) correspondence pairs.
            dy_window : Maximum vertical distance (pixels) between two matches
                        for one to count as a supporter of the other.
            d_tol     : Maximum allowed disparity difference (pixels) between
                        two matches for them to be considered consistent.

        Returns:
            inliers  : Matches that passed the relaxation filter.
            outliers : Matches that were removed as likely false matches.
        """
        n = len(matches)
        if n < 4:
            logger.info("Relaxation: too few matches (%d), skipped", n)
            return matches, []

        pts1 = np.array([m[0] for m in matches], dtype=np.float32)
        pts2 = np.array([m[1] for m in matches], dtype=np.float32)

        # Disparity for each match: d = x_right - x_left
        # A large positive disparity means the point is close to the camera.
        disparities = pts2[:, 0] - pts1[:, 0]
        y_coords    = pts1[:, 1]

        # Build N x N pairwise distance matrices using NumPy broadcasting.
        # dy[i,j] = |y_i - y_j|  — vertical distance between match i and match j
        dy = np.abs(y_coords[:, None] - y_coords[None, :])
        # dd[i,j] = |d_i - d_j|  — disparity difference between match i and match j
        dd = np.abs(disparities[:, None] - disparities[None, :])
        # Diagonal mask: a match should not count as its own supporter
        eye = np.eye(n, dtype=bool)

        # votes[i] = number of neighbours that support match i
        votes = ((dy <= dy_window) & (dd <= d_tol) & ~eye).sum(axis=1)

        # Keep matches whose support is at or above the 25th percentile.
        # Using a percentile (instead of a fixed threshold) makes the filter
        # adaptive to the overall quality of the match set.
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

    # ------------------------------------------------------------------
    # Task 4 & 6: Normalised DLT (Direct Linear Transform)
    # ------------------------------------------------------------------

    @staticmethod
    def compute_F_normalized_dlt(
        pts1: np.ndarray,
        pts2: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Estimate the fundamental matrix (F) using the normalised 8-point DLT algorithm (Tasks 4 & 6).

        The fundamental matrix F (3x3) encodes the epipolar geometry between two
        camera views.  For every true correspondence x1 (left image) <-> x2 (right image)
        in homogeneous coordinates, it satisfies:

            x2^T @ F @ x1 = 0          (epipolar constraint)

        This means: x1 and x2 lie on conjugate epipolar lines defined by F.

        Algorithm:
            1. Normalise both point sets so that their centroid is at the origin
               and the mean distance from the origin equals sqrt(2).
               Normalisation is critical — without it the SVD is numerically unstable
               because pixel coordinates can be in the hundreds or thousands.

            2. Build the design matrix A (N x 9).
               Expanding the epipolar constraint  x2^T F x1 = 0  for each
               correspondence gives one linear equation in the 9 entries of F:
               [x2*x1, x2*y1, x2, y2*x1, y2*y1, y2, x1, y1, 1] . f = 0
               Stacking N such equations gives  A f = 0  (over-determined system).

            3. Solve  A f = 0  via SVD (Singular Value Decomposition).
               A = U * S * V^T.  The solution f is the last row of V^T,
               i.e. the right singular vector corresponding to the smallest
               singular value.  Reshape f into the 3x3 fundamental matrix F.

            4. Enforce the rank-2 constraint.
               A valid fundamental matrix must have exactly rank 2 (rank 3 would
               mean the cameras are at the same position).  Decompose F = U S V^T
               and set the smallest singular value S[-1] to 0:
                   F_rank2 = U * diag(s1, s2, 0) * V^T

            5. Denormalise: convert F back from normalised to original pixel coordinates.
               If T1 and T2 are the normalisation transforms for pts1 and pts2:
                   F_original = T2^T @ F_normalised @ T1

        Args:
            pts1 : (N, 2) float64 — point coordinates in the left image (pixels).
            pts2 : (N, 2) float64 — corresponding coordinates in the right image (pixels).

        Returns:
            (3, 3) float64 fundamental matrix F, or None if fewer than 8 points were given.
        """
        n = len(pts1)
        if n < 8:
            logger.warning("compute_F_normalized_dlt: need >= 8 points, got %d", n)
            return None

        pts1 = np.asarray(pts1, dtype=np.float64)
        pts2 = np.asarray(pts2, dtype=np.float64)

        def _normalize(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            """Normalise a point set and return (normalised_points, transform_matrix T).

            Normalisation steps:
                1. Translate so the centroid becomes the origin:
                       p_centered = p - mean(p)
                2. Scale so the mean Euclidean distance from the origin equals sqrt(2):
                       scale = sqrt(2) / mean_distance
                3. The combined 3x3 normalisation transform T is:
                       T = | scale    0    -scale * cx |
                           |   0    scale  -scale * cy |
                           |   0      0         1      |
                   where (cx, cy) is the centroid of the original points.

            Applying T to a homogeneous point [x, y, 1]^T gives the normalised point.
            """
            centroid  = pts.mean(axis=0)
            centered  = pts - centroid
            mean_dist = np.sqrt((centered ** 2).sum(axis=1)).mean()
            if mean_dist < 1e-10:
                mean_dist = 1.0
            # Scale factor so that the mean distance from the origin becomes sqrt(2)
            scale = np.sqrt(2.0) / mean_dist
            T = np.array([
                [scale, 0,     -scale * centroid[0]],
                [0,     scale, -scale * centroid[1]],
                [0,     0,      1.0                ],
            ])
            # Apply T: convert to homogeneous [x, y, 1], multiply by T, take x and y
            pts_h    = np.column_stack([pts, np.ones(len(pts))])
            pts_norm = (T @ pts_h.T).T[:, :2]
            return pts_norm, T

        p1n, T1 = _normalize(pts1)
        p2n, T2 = _normalize(pts2)

        # ------------------------------------------------------------------
        # Build the design matrix A (N x 9).
        #
        # The epipolar constraint  x2^T F x1 = 0  expanded element-wise is:
        #   x2*x1*F11 + x2*y1*F12 + x2*F13
        # + y2*x1*F21 + y2*y1*F22 + y2*F23
        # +    x1*F31 +    y1*F32 +    F33  = 0
        #
        # This is a dot product:  a_i . f = 0,
        # where the row vector a_i for correspondence i is:
        #   a_i = [x2*x1, x2*y1, x2, y2*x1, y2*y1, y2, x1, y1, 1]
        # and f = [F11, F12, F13, F21, F22, F23, F31, F32, F33] (vectorised F).
        # Stacking all N rows gives the matrix A of shape (N, 9).
        # ------------------------------------------------------------------
        x1, y1 = p1n[:, 0], p1n[:, 1]
        x2, y2 = p2n[:, 0], p2n[:, 1]
        ones = np.ones(n)
        A = np.column_stack([
            x2 * x1, x2 * y1, x2,
            y2 * x1, y2 * y1, y2,
            x1,      y1,      ones,
        ])

        # ------------------------------------------------------------------
        # Solve A f = 0 via SVD: A = U * S * V^T
        # The least-squares solution f is the last row of V^T,
        # i.e. the right singular vector with the smallest singular value.
        # Reshape the 9-element vector f back into the 3x3 matrix F.
        # ------------------------------------------------------------------
        _, _, Vt = np.linalg.svd(A)
        F = Vt[-1].reshape(3, 3)

        # ------------------------------------------------------------------
        # Enforce the rank-2 constraint on F.
        #
        # A valid fundamental matrix must have rank 2 (not 3).  The SVD gives
        # F = U * diag(s1, s2, s3) * V^T.  Setting s3 = 0 projects F onto the
        # closest rank-2 matrix:
        #   F_rank2 = U * diag(s1, s2, 0) * V^T
        #
        # Without this step, F would have rank 3 and the epipolar lines computed
        # from it would not intersect at a single point (the epipole).
        # ------------------------------------------------------------------
        U, S, Vt2 = np.linalg.svd(F)
        logger.debug("compute_F_normalized_dlt: singular values before rank-2 enforcement: %s", S)
        S[-1] = 0.0   # enforce rank 2: drop the smallest singular value
        F = U @ np.diag(S) @ Vt2

        # ------------------------------------------------------------------
        # Denormalise: convert F back to original (pixel) coordinate space.
        #
        # F was estimated for normalised coordinates p1n = T1 @ p1
        # and p2n = T2 @ p2.  To get the fundamental matrix for the original
        # pixel coordinates we apply the inverse normalisation:
        #   F_original = T2^T @ F_normalised @ T1
        # ------------------------------------------------------------------
        F = T2.T @ F @ T1

        # Normalise F so that max(|F|) = 1 for numerical stability.
        # The scale of F does not affect the epipolar constraint (only the sign matters).
        max_val = np.abs(F).max()
        if max_val > 1e-10:
            F = F / max_val

        logger.debug("compute_F_normalized_dlt: F =\n%s", F)
        return F

    # ------------------------------------------------------------------
    # Helper: Sampson distance
    # ------------------------------------------------------------------

    @staticmethod
    def sampson_distances(
        F: np.ndarray,
        pts1_h: np.ndarray,
        pts2_h: np.ndarray,
    ) -> np.ndarray:
        """Compute the Sampson distance for N point correspondences in batch.

        The Sampson distance measures how well a point pair (x1, x2) fits the
        fundamental matrix F (i.e. how well the epipolar constraint is satisfied).
        It is a first-order approximation to the geometric reprojection error and
        is the standard inlier metric for RANSAC on the fundamental matrix.

        A small Sampson distance means the correspondence is consistent with F.
        A large value means the match is likely a false correspondence (outlier).

        Formula:
            numerator   = ( x2^T @ F @ x1 )^2
                          — squared algebraic epipolar error:
                            0 for a perfect match, large for a bad match.

            denominator = (F @ x1)_x^2 + (F @ x1)_y^2
                        + (F^T @ x2)_x^2 + (F^T @ x2)_y^2
                          — sum of squared x/y components of the epipolar lines
                            through x1 (in the right image) and x2 (in the left image).
                            Normalises the error by the "steepness" of the lines.

            sampson_distance = numerator / denominator

        Args:
            F      : (3, 3) fundamental matrix.
            pts1_h : (N, 3) homogeneous left-image coordinates  [x, y, 1].
            pts2_h : (N, 3) homogeneous right-image coordinates [x, y, 1].

        Returns:
            (N,) array of Sampson distances. Smaller values indicate better matches.
        """
        # Compute F @ x1 for all N points: gives the epipolar line in the right image.
        # Compute F^T @ x2 for all N points: gives the epipolar line in the left image.
        Fp1  = (F   @ pts1_h.T).T    # shape (N, 3): epipolar lines l2 = F @ x1 in right image
        Ftp2 = (F.T @ pts2_h.T).T    # shape (N, 3): epipolar lines l1 = F^T @ x2 in left image

        # Numerator: (x2^T @ F @ x1)^2  — squared algebraic epipolar error
        # This is 0 if x2 lies exactly on the epipolar line defined by x1 through F.
        numerator = (pts2_h * Fp1).sum(axis=1) ** 2

        # Denominator: sum of squared x and y components of both epipolar lines.
        # The z-component (index 2) is ignored — it is a scale factor in homogeneous coords.
        denominator = (
            Fp1[:, 0] ** 2 + Fp1[:, 1] ** 2        # epipolar line in right image
            + Ftp2[:, 0] ** 2 + Ftp2[:, 1] ** 2    # epipolar line in left image
        )
        # Clamp denominator to avoid division by zero for degenerate configurations
        return numerator / np.maximum(denominator, 1e-10)

    # ------------------------------------------------------------------
    # Task 5 & 6: RANSAC with Bucketing
    # ------------------------------------------------------------------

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
        """Robustly estimate the fundamental matrix (F) using RANSAC with bucketing (Tasks 5 & 6).

        Problem: some matches are wrong (outliers). Directly estimating F from all matches
        would yield a distorted result.  RANSAC solves this by repeatedly sampling small
        random subsets, estimating F from each subset, and keeping the F that best explains
        the most matches (inliers).

        Why bucketing?
        Standard RANSAC samples matches uniformly at random, which can accidentally pick
        all points from the same image region — leading to a poorly constrained F.
        The bucketing technique divides the image into a grid (n_buckets_x x n_buckets_y)
        and always picks one match from each occupied grid cell.  This guarantees spatial
        coverage across the whole image, which greatly improves the stability of F.

        RANSAC loop (repeated n_iter times):
            1. SAMPLE   — pick 1 match from each non-empty grid bucket.
                          Pad to at least 8 points (minimum for the 8-point algorithm) if needed.
            2. ESTIMATE — compute F from the sample using the normalised DLT algorithm.
            3. SCORE    — classify all N matches as inliers or outliers:
                          A match is an inlier if its Sampson distance < threshold^2.
                          Sampson distance measures how well the match fits F.
            4. UPDATE   — if this iteration found more inliers than any previous one,
                          save this F as the best estimate so far.

        threshold (pixels):
            Controls how strictly a match must agree with F to be counted as an inlier.
            Concretely: a match (x1, x2) is an inlier when
                sampson_distance(F, x1, x2) < threshold^2
            Small threshold → only very precise matches are accepted (fewer inliers, more accurate F).
            Large threshold → more matches accepted (more inliers, but F may be less precise).
            Typical value: 1.0 – 3.0 pixels.

        n_iter (number of iterations):
            More iterations increase the probability that at least one sampled subset
            consists entirely of true inliers, which is necessary to estimate a correct F.
            Rule of thumb: with 50% inlier rate and 8 sampled points, ~300 iterations
            are needed for a 99% success probability.

        After the loop (Task 6 — refit from all inliers):
            5. REFIT — recompute F using ALL inlier matches for maximum accuracy.
                       Using more points (instead of just the minimal sample) gives a
                       more stable least-squares solution via the normalised DLT.

        Args:
            matches     : List of ((x1,y1),(x2,y2)) correspondences.
            img_width   : Image width in pixels (used to define the bucket grid).
            img_height  : Image height in pixels.
            n_iter      : Number of RANSAC iterations (more = more reliable but slower).
            threshold   : Sampson distance threshold in pixels to classify inliers.
            n_buckets_x : Number of grid columns for bucketing.
            n_buckets_y : Number of grid rows for bucketing.

        Returns:
            F_matrix        : Best (3, 3) fundamental matrix found, or None if failed.
            inlier_matches  : Matches consistent with F_matrix (small Sampson distance).
            outlier_matches : Matches inconsistent with F_matrix (large Sampson distance).
        """
        n = len(matches)
        if n < 8:
            logger.warning("RANSAC: too few matches (%d), need at least 8", n)
            return None, matches, []

        pts1 = np.array([m[0] for m in matches], dtype=np.float64)
        pts2 = np.array([m[1] for m in matches], dtype=np.float64)

        # Convert to homogeneous coordinates [x, y, 1] for the Sampson distance formula
        ones   = np.ones((n, 1))
        pts1_h = np.hstack([pts1, ones])   # (N, 3) left-image points
        pts2_h = np.hstack([pts2, ones])   # (N, 3) right-image points

        # ------------------------------------------------------------------
        # Bucketing: assign each match to a grid cell based on its left-image
        # (x, y) position so we can draw spatially distributed samples.
        # Cell size: (img_width / n_buckets_x) x (img_height / n_buckets_y)
        # ------------------------------------------------------------------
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

        rng        = np.random.default_rng(42)   # fixed seed for reproducibility
        best_count = 0
        best_mask: Optional[np.ndarray] = None
        best_F:    Optional[np.ndarray] = None
        # Compare squared Sampson distances to avoid a sqrt per match per iteration
        thr_sq = threshold ** 2

        for iteration in range(n_iter):

            # --- Step 1: Sample one match per occupied bucket (spatial coverage) ---
            sample_idx: List[int] = []
            for idx_list in buckets.values():
                sample_idx.append(int(rng.choice(idx_list)))

            # Pad to at least 8 unique indices if fewer than 8 buckets are occupied.
            # 8 is the minimum number of correspondences required by the 8-point algorithm.
            if len(sample_idx) < 8:
                extra = rng.choice(n, size=8 - len(sample_idx), replace=False)
                sample_idx.extend(extra.tolist())
            sample_idx = list(set(sample_idx))   # remove duplicates

            # --- Step 2: Estimate the fundamental matrix F from this minimal sample ---
            F_cand = Fundamental.compute_F_normalized_dlt(
                pts1[sample_idx], pts2[sample_idx]
            )
            if F_cand is None:
                continue

            # --- Step 3: Count inliers using the Sampson distance ---
            # A match is an inlier if its Sampson distance is below the threshold^2.
            # Sampson distance measures how closely x2^T F x1 ≈ 0 is satisfied.
            dists       = Fundamental.sampson_distances(F_cand, pts1_h, pts2_h)
            inlier_mask = dists < thr_sq
            count       = int(inlier_mask.sum())

            # --- Step 4: Keep the F with the most inliers found so far ---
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

        # ------------------------------------------------------------------
        # Task 6: Recompute the fundamental matrix F from ALL inliers.
        #
        # During RANSAC, F was estimated from a small random sample (as few as 8 points).
        # Now that we know which matches are inliers, we re-run the normalised DLT on
        # ALL inlier matches.  More points → more stable least-squares solution → better F.
        # ------------------------------------------------------------------
        if len(inlier_idx) >= 8:
            F_final = Fundamental.compute_F_normalized_dlt(
                pts1[inlier_idx], pts2[inlier_idx]
            )
            if F_final is None:
                F_final = best_F
            logger.info(
                "RANSAC: fundamental matrix F recomputed from all %d inliers (Task 6)",
                len(inlier_idx),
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

    # ------------------------------------------------------------------
    # Task 7: Epipolar line visualisation
    # ------------------------------------------------------------------

    @staticmethod
    def draw_epipolar_lines(
        img_left: np.ndarray,
        img_right: np.ndarray,
        F: np.ndarray,
        inliers: MatchList,
        outliers: Optional[MatchList] = None,
        max_lines: int = 50,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Draw epipolar lines and point correspondences in both images (Task 7).

        An epipolar line for a point x1 in the left image is the line in the right
        image on which the corresponding point x2 must lie (and vice versa).
        All epipolar lines in one image intersect at a single point called the epipole.

        For each inlier match (x1, y1) <-> (x2, y2):
          - Epipolar line in the RIGHT image:  l2 = F @ [x1, y1, 1]^T
            (the fundamental matrix F maps a left-image point to its epipolar line in the right image)
          - Epipolar line in the LEFT image:   l1 = F^T @ [x2, y2, 1]^T
            (the transpose F^T maps a right-image point to its epipolar line in the left image)

          Both lines are in homogeneous line coordinates [a, b, c] where  a*x + b*y + c = 0.
          Inlier keypoints are drawn as GREEN crosses.
          Outlier keypoints are drawn as RED crosses (no epipolar lines, since they don't fit F).

        Args:
            img_left  : Left BGR image.
            img_right : Right BGR image.
            F         : (3, 3) fundamental matrix.
            inliers   : Inlier match list (up to max_lines lines are drawn).
            outliers  : Optional outlier match list (keypoints only, no lines).
            max_lines : Maximum number of epipolar lines to draw (for readability).

        Returns:
            annotated_left  : Left image with epipolar lines and keypoints drawn.
            annotated_right : Right image with epipolar lines and keypoints drawn.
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

            # --- Epipolar line in the right image ---
            # l2 = F @ x1_h    where x1_h = [x1, y1, 1]^T (homogeneous coordinates)
            # l2 = [a, b, c] defines the line  a*x + b*y + c = 0  in the right image.
            # This is the line on which x2 must lie if the match is correct.
            p1_h = np.array([float(x1), float(y1), 1.0])
            l2   = F @ p1_h
            _draw_epipolar_line(out_right, l2, w_r, h_r)

            # --- Epipolar line in the left image ---
            # l1 = F^T @ x2_h    where x2_h = [x2, y2, 1]^T
            # l1 = [a, b, c] defines the line  a*x + b*y + c = 0  in the left image.
            p2_h = np.array([float(x2), float(y2), 1.0])
            l1   = F.T @ p2_h
            _draw_epipolar_line(out_left, l1, w_l, h_l)

            # Draw inlier keypoints as green crosses (consistent with F)
            cv2.line(out_left,  (x1 - radius, y1), (x1 + radius, y1), _INLIER_COLOR, 2)
            cv2.line(out_left,  (x1, y1 - radius), (x1, y1 + radius), _INLIER_COLOR, 2)
            cv2.line(out_right, (x2 - radius, y2), (x2 + radius, y2), _INLIER_COLOR, 2)
            cv2.line(out_right, (x2, y2 - radius), (x2, y2 + radius), _INLIER_COLOR, 2)

        # Draw outlier keypoints as red crosses (inconsistent with F — no lines drawn)
        if outliers:
            for (x1, y1), (x2, y2) in outliers:
                cv2.line(out_left,  (x1 - radius, y1), (x1 + radius, y1), _OUTLIER_COLOR, 1)
                cv2.line(out_left,  (x1, y1 - radius), (x1, y1 + radius), _OUTLIER_COLOR, 1)
                cv2.line(out_right, (x2 - radius, y2), (x2 + radius, y2), _OUTLIER_COLOR, 1)
                cv2.line(out_right, (x2, y2 - radius), (x2, y2 + radius), _OUTLIER_COLOR, 1)

        return out_left, out_right


# ---------------------------------------------------------------------------
# Module-internal helper
# ---------------------------------------------------------------------------

def _draw_epipolar_line(
    img: np.ndarray,
    line: np.ndarray,
    width: int,
    height: int,
) -> None:
    """Draw a projective line given in homogeneous line coordinates [a, b, c].

    The line equation is:  a*x + b*y + c = 0
    (a, b, c are the homogeneous line coefficients returned by F @ point)

    To draw the line across the image we compute two endpoints:
      - At the left edge  (x = 0):         y = -(a*0 + c) / b  =  -c / b
      - At the right edge (x = width - 1): y = -(a*(width-1) + c) / b

    Special case — near-vertical lines (b ≈ 0):
      The formula above divides by b, which would be unstable.
      Instead, compute the x-intercept:  x = -c / a  and draw a vertical line.

    Args:
        img    : BGR image to draw on (modified in place).
        line   : [a, b, c] homogeneous line coefficients.
        width  : Image width in pixels.
        height : Image height in pixels.
    """
    a, b, c = float(line[0]), float(line[1]), float(line[2])

    if abs(b) < 1e-10:
        # Near-vertical line: solve for x using  a*x + c = 0  →  x = -c / a
        if abs(a) < 1e-10:
            return  # degenerate line (all coefficients near zero) — skip
        x = int(round(-c / a))
        cv2.line(img, (x, 0), (x, height - 1), _LINE_COLOR, 1)
    else:
        # General case: compute y at both horizontal edges of the image.
        # Formula: y = -(a*x + c) / b
        y0 = int(round(-(a * 0           + c) / b))   # y at left edge  (x = 0)
        y1 = int(round(-(a * (width - 1) + c) / b))   # y at right edge (x = width - 1)
        cv2.line(img, (0, y0), (width - 1, y1), _LINE_COLOR, 1)
