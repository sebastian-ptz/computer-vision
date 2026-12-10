"""
manager.py — Application logic layer between the GUI and the CV model classes.

AppManager is the single place that decides:
  - which algorithms to run,
  - when to recompute cached results (e.g. feature points, matches),
  - what to display in the two image panels.

It holds no widgets itself — it only reads values from the GUI via the _get_*
getter methods and writes results back via gui._set_pixmap().

Display modes (determined from the radio buttons in the GUI):
  "original"  — show the raw loaded images unchanged.
  "edges"     — run the Canny edge detector (Keytracer) and overlay the edges.
  "features"  — detect Shi-Tomasi corners (Features) and draw them as crosses.
  "matches"   — find SSD correspondences (Matches) and draw connecting lines.
  "epipolar"  — estimate the fundamental matrix F via Relaxation + RANSAC
                (Fundamental) and draw epipolar lines in both images.

Caching strategy:
  Feature points are recomputed only when max_corners changes or when no
  points have been detected yet.  Matches are recomputed when max_corners or
  max_matches changes, or when the match list is empty.  This avoids
  re-running expensive algorithms on every minor GUI interaction.
"""

import logging

import cv2

from models.keytracer import Keytracer
from models.features import Features
from models.matches import Matches
from models.fundamental import Fundamental

logger = logging.getLogger("vision.manager")


class AppManager:
    """Connects the GUI to the CV algorithms and manages cached computation state.

    Args:
        gui : The ComputerVisionGUI instance.  AppManager reads image data and
              parameter values from it and writes display results back to it.
    """

    def __init__(self, gui):
        self.gui = gui

        # --- Cached match state ---
        # Matches are expensive to compute (SSD over all keypoint pairs).
        # They are cached and only recomputed when inputs change.
        self.matches: list = []          # current list of ((x1,y1),(x2,y2)) pairs
        self.extrema: list = []          # matches removed by IQR outlier filter
        self.extrema_removed: bool = False

        # --- Cached feature points ---
        # Shi-Tomasi corners are recomputed only when max_corners changes.
        self.feature_points_left  = None   # (N, 2) float32 array for the left image
        self.feature_points_right = None   # (M, 2) float32 array for the right image
        self._last_max_corners    = None   # tracks last used max_corners value
        self._last_max_matches    = None   # tracks last used max_matches value

        # --- Epipolar mode state ---
        # F (fundamental matrix) and inlier/outlier classification are computed
        # fresh each time the user switches to Epipolar mode.
        self.F_matrix        = None   # (3, 3) fundamental matrix, None if not yet computed
        self.inliers:  list  = []     # matches consistent with F
        self.outliers_ransac: list = []  # matches rejected by RANSAC

    def _recompute_features(self):
        """Detect Shi-Tomasi corners in both images and cache the results.

        Converts both images to grayscale first (Shi-Tomasi works on intensity,
        not colour).  The result is stored in self.feature_points_left/right
        so it can be reused across multiple display modes without re-running
        the detector.
        """
        max_corners = self.gui._get_max_corners()
        logger.info("_recompute_features: max_corners=%d", max_corners)
        # Convert BGR images to grayscale for the corner detector
        left_gray  = cv2.cvtColor(self.gui.left_img,  cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(self.gui.right_img, cv2.COLOR_BGR2GRAY)
        self.feature_points_left  = Features.detect_features(left_gray,  max_corners=max_corners)
        self.feature_points_right = Features.detect_features(right_gray, max_corners=max_corners)
        self._last_max_corners = max_corners

    def handle_control_change(self):
        """Main entry point — called by the GUI whenever any control changes.

        This method:
          1. Checks whether cached feature points are still valid.
          2. Checks whether the match cache needs to be invalidated.
          3. Reads the current display mode from the radio buttons.
          4. Runs the appropriate algorithm(s) and updates the image panels.

        All exceptions are caught and logged as errors so that a bug in one
        algorithm does not crash the entire application.
        """
        # Do nothing if images have not been loaded yet
        if self.gui.left_img is None or self.gui.right_img is None:
            return

        # --- Check if feature points need to be recomputed ---
        # This happens on first load or whenever the user changes max_corners.
        max_corners = self.gui._get_max_corners()
        max_corners_changed = (self._last_max_corners != max_corners)
        if max_corners_changed or self.feature_points_left is None or self.feature_points_right is None:
            self._recompute_features()
            self.matches = None   # feature change invalidates existing matches

        # --- Check if max_matches changed ---
        # Changing max_matches resets the match cache and the extrema state.
        max_matches = self.gui._get_max_matches() if hasattr(self.gui, "_get_max_matches") else None
        if self._last_max_matches is None:
            self._last_max_matches = max_matches
        max_matches_changed = (max_matches != self._last_max_matches)
        if max_matches_changed:
            self._last_max_matches = max_matches
            if hasattr(self.gui, "checkbox_remove_extrema"):
                self.gui.checkbox_remove_extrema.setChecked(False)
            self.extrema_removed = False
            self.extrema  = []
            self.matches  = None

        # --- Determine the active display mode from the radio buttons ---
        if self.gui.radio_trace.isChecked():
            display_mode = "edges"
        elif self.gui.radio_features.isChecked():
            display_mode = "features"
        elif self.gui.radio_matches.isChecked():
            display_mode = "matches"
        elif hasattr(self.gui, "radio_epipolar") and self.gui.radio_epipolar.isChecked():
            display_mode = "epipolar"
        else:
            display_mode = "original"

        self.gui.display_mode = display_mode
        logger.debug("handle_control_change: display_mode=%s", display_mode)

        # --- Run the algorithm for the active mode and update the display ---
        # All cases are wrapped in a single try/except so any unexpected error
        # is logged in red in the GUI log panel rather than crashing the app.
        try:
            match display_mode:

                case "edges":
                    # Convert to grayscale — Canny edge detection works on intensity values.
                    left_gray  = cv2.cvtColor(self.gui.left_img,  cv2.COLOR_BGR2GRAY)
                    right_gray = cv2.cvtColor(self.gui.right_img, cv2.COLOR_BGR2GRAY)
                    # Run the Canny detector (5 stages: blur → Sobel → NMS → threshold → BFS)
                    edges_left  = Keytracer.trace_edges(left_gray)
                    edges_right = Keytracer.trace_edges(right_gray)
                    # Overlay detected edges (value=255) in cyan on the colour image
                    overlay_left  = Keytracer.overlay_edges(self.gui.left_img,  edges_left)
                    overlay_right = Keytracer.overlay_edges(self.gui.right_img, edges_right)
                    self.gui._set_pixmap(self.gui.left_widget,  overlay_left)
                    self.gui._set_pixmap(self.gui.right_widget, overlay_right)

                case "features":
                    # Feature points were already computed in _recompute_features().
                    # Just draw crosses at each detected corner location.
                    drawnpoints_left  = Features.draw_freatures_crosses(
                        self.gui.left_img,  self.feature_points_left
                    )
                    drawnpoints_right = Features.draw_freatures_crosses(
                        self.gui.right_img, self.feature_points_right
                    )
                    # Switching to Features mode resets any cached matches,
                    # since the user may change max_corners before switching to Matches.
                    self.matches = None
                    self.extrema = []
                    self.extrema_removed = False
                    self.gui._set_pixmap(self.gui.left_widget,  drawnpoints_left)
                    self.gui._set_pixmap(self.gui.right_widget, drawnpoints_right)

                case "matches":
                    # Convert to grayscale — SSD patch comparison works on intensity.
                    left_gray  = cv2.cvtColor(self.gui.left_img,  cv2.COLOR_BGR2GRAY)
                    right_gray = cv2.cvtColor(self.gui.right_img, cv2.COLOR_BGR2GRAY)
                    # Draw the keypoints on a copy of the colour images for visualisation
                    left_with_kp  = Features.draw_freatures_crosses(
                        self.gui.left_img,  self.feature_points_left
                    )
                    right_with_kp = Features.draw_freatures_crosses(
                        self.gui.right_img, self.feature_points_right
                    )

                    # Recompute matches only when necessary (inputs changed or cache empty)
                    if (self.matches is None or len(self.matches) == 0
                            or max_corners_changed or max_matches_changed):
                        self.matches = Matches.find_machtes(
                            left_gray, right_gray,
                            self.feature_points_left, self.feature_points_right,
                        )
                        self.extrema = []
                        self.extrema_removed = False

                    # --- Remove Extrema checkbox ---
                    # When checked: apply IQR outlier filter on disparity values.
                    # When unchecked after filtering: re-add the removed matches.
                    if (hasattr(self.gui, "checkbox_remove_extrema")
                            and self.gui.checkbox_remove_extrema.isChecked()):
                        if not self.extrema_removed:
                            # First time the checkbox is ticked — run IQR filter
                            filtered, extrema = Matches.remove_extrema(self.matches)
                            self.matches = filtered
                            self.extrema = extrema
                            self.extrema_removed = True
                    else:
                        if self.extrema_removed:
                            # Checkbox was unchecked — restore the removed matches
                            self.matches = Matches.add_extrema(self.matches, self.extrema)
                            self.extrema = []
                            self.extrema_removed = False

                    # Limit the number of drawn matches without discarding them from cache
                    matches_to_draw = self.matches
                    if max_matches is not None and len(self.matches) > max_matches:
                        matches_to_draw = self.matches[:max_matches]

                    alpha = self.gui._get_alpha() if hasattr(self.gui, "_get_alpha") else 0.5

                    # draw_matches places both images side by side and draws lines between them.
                    # We split the result back into left/right halves for the two panels.
                    vis = Matches.draw_matches(
                        left_with_kp, right_with_kp, matches_to_draw,
                        line_color=(0, 200, 200), alpha=alpha,
                    )
                    left_width = self.gui.left_img.shape[1]
                    self.gui._set_pixmap(self.gui.left_widget,  vis[:, :left_width])
                    self.gui._set_pixmap(self.gui.right_widget, vis[:, left_width:])

                case "epipolar":
                    # Convert to grayscale for SSD matching (needed if matches not cached)
                    left_gray  = cv2.cvtColor(self.gui.left_img,  cv2.COLOR_BGR2GRAY)
                    right_gray = cv2.cvtColor(self.gui.right_img, cv2.COLOR_BGR2GRAY)

                    # Recompute matches if the cache is stale or empty
                    if (self.matches is None or len(self.matches) == 0
                            or max_corners_changed or max_matches_changed):
                        logger.info("Epipolar: computing matches …")
                        self.matches = Matches.find_machtes(
                            left_gray, right_gray,
                            self.feature_points_left, self.feature_points_right,
                        )
                        self.extrema = []
                        self.extrema_removed = False
                        self.F_matrix = None   # stale matches → F must be recomputed

                    # --- Task 3: Relaxation ---
                    # Remove matches whose disparity is inconsistent with their neighbours.
                    # This pre-filters gross outliers before the more expensive RANSAC step.
                    relaxed, relaxed_out = Fundamental.relaxation(self.matches)
                    logger.info("Epipolar: %d matches after relaxation", len(relaxed))

                    # --- Tasks 5 & 6: RANSAC with bucketing ---
                    # Robustly estimate the fundamental matrix F from the relaxed matches.
                    # threshold: Sampson distance (pixels) below which a match is an inlier.
                    # n_iter: number of random sample-estimate-score cycles.
                    threshold = self.gui._get_ransac_threshold() if hasattr(self.gui, "_get_ransac_threshold") else 2.0
                    n_iter    = self.gui._get_ransac_iterations() if hasattr(self.gui, "_get_ransac_iterations") else 200
                    h, w = self.gui.left_img.shape[:2]

                    F, inliers, outliers_r = Fundamental.ransac_with_bucketing(
                        relaxed, img_width=w, img_height=h,
                        n_iter=n_iter, threshold=threshold,
                    )
                    self.F_matrix        = F
                    self.inliers         = inliers
                    self.outliers_ransac = outliers_r

                    # --- Task 7: Draw epipolar lines ---
                    # For each inlier (x1,y1)↔(x2,y2):
                    #   right image: l2 = F @ [x1, y1, 1]^T  (orange line)
                    #   left  image: l1 = F^T @ [x2, y2, 1]^T (orange line)
                    # Inliers: green cross.  Outliers: red cross (no line).
                    if F is not None:
                        vis_left, vis_right = Fundamental.draw_epipolar_lines(
                            self.gui.left_img, self.gui.right_img, F,
                            inliers, outliers_r,
                        )
                    else:
                        logger.warning(
                            "Epipolar: RANSAC could not estimate a fundamental matrix F — "
                            "try increasing the number of matches or adjusting the threshold"
                        )
                        vis_left  = self.gui.left_img.copy()
                        vis_right = self.gui.right_img.copy()

                    self.gui._set_pixmap(self.gui.left_widget,  vis_left)
                    self.gui._set_pixmap(self.gui.right_widget, vis_right)

                case "original" | _:
                    # No processing — just display the raw loaded images
                    self.gui._set_pixmap(self.gui.left_widget,  self.gui.left_img)
                    self.gui._set_pixmap(self.gui.right_widget, self.gui.right_img)

        except Exception:
            # Catch-all: log the full traceback in red in the GUI log panel.
            # This prevents any algorithm bug from crashing the application.
            logger.error(
                "Error in display mode '%s'", display_mode, exc_info=True
            )
