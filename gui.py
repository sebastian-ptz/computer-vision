"""
gui.py — PySide6 GUI for the Computer Vision Stereo Application.

Layout (top to bottom):
  1. Image display   — two QLabel panels side by side showing the left and right image.
  2. Image selection — two QComboBox dropdowns to pick the left/right image from the Images/ folder.
  3. Parameter row   — numeric inputs for Corners, Matches and Alpha (line opacity).
  4. RANSAC row      — inputs for the RANSAC threshold (pixels) and number of iterations.
  5. Mode row        — radio buttons to switch the display mode; checkbox to filter outlier matches.
  6. Log panel       — scrollable read-only text area showing all vision.* log messages in real time.

Display modes (selected via radio buttons):
  Original  — raw loaded images, no processing.
  Edges     — Canny edge detection overlay (Keytracer).
  Features  — Shi-Tomasi corner keypoints drawn as crosses (Features).
  Matches   — SSD stereo correspondences drawn as lines between both images (Matches).
  Epipolar  — Fundamental matrix estimation + epipolar line visualisation (Fundamental).

Images are stored internally as BGR uint8 NumPy arrays (cv2 convention).
cv2.cvtColor (BGR → RGB) is called only when converting to QImage for display.
"""

import logging
import os

import cv2
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QDoubleValidator, QFont, QImage, QIntValidator, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMenuBar,
    QRadioButton,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from manager import AppManager

logger = logging.getLogger("vision.gui")


# ---------------------------------------------------------------------------
# Qt logging handler
#
# Bridges Python's logging module to a QTextEdit widget so log messages
# appear live in the GUI footer.
#
# Why use a signal/slot instead of writing to the widget directly?
# Qt requires that all widget updates happen on the main (GUI) thread.
# Emitting a signal is thread-safe — Qt will deliver it on the correct thread.
# ---------------------------------------------------------------------------

class _LogSignalEmitter(QObject):
    """Minimal QObject whose sole purpose is to own the Qt signal.

    Signals must be class attributes on a QObject subclass — they cannot be
    defined on a plain logging.Handler.  This wrapper solves that constraint.
    """
    message_logged = Signal(str)


class _QtLogHandler(logging.Handler):
    """Custom logging.Handler that forwards formatted log records to a QTextEdit.

    Usage:
        handler = _QtLogHandler(some_text_edit)
        logging.getLogger("vision").addHandler(handler)

    Every log record emitted by any vision.* logger will then appear in the
    text widget, with ERROR/WARNING/CRITICAL lines highlighted in red.

    Args:
        text_widget : The QTextEdit that will receive the log messages.
    """

    # Log levels that should be highlighted red in the panel
    _ERROR_LEVELS = {logging.ERROR, logging.CRITICAL, logging.WARNING}

    def __init__(self, text_widget: QTextEdit) -> None:
        super().__init__()
        self._emitter = _LogSignalEmitter()
        # Connect: when _emitter fires message_logged, append the string to the widget.
        # Because this connection is made on the GUI thread, Qt will always deliver
        # the signal on the GUI thread regardless of which thread calls emit().
        self._emitter.message_logged.connect(text_widget.append)

    def emit(self, record: logging.LogRecord) -> None:
        """Format the log record and forward it to the connected QTextEdit.

        ERROR, CRITICAL and WARNING messages are wrapped in a red HTML <span>
        so they stand out visually.  Special HTML characters in the message
        (e.g. < > & from stack traces) are escaped first so they don't break
        the HTML rendering.
        """
        try:
            msg = self.format(record)
            if record.levelno in self._ERROR_LEVELS:
                safe = msg.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                html = f'<span style="color:red;">{safe}</span>'
                self._emitter.message_logged.emit(html)
            else:
                self._emitter.message_logged.emit(msg)
        except Exception:
            self.handleError(record)


class ComputerVisionGUI(QWidget):
    """Main application window for the stereo computer vision demo.

    Responsibilities:
      - Scan the images folder and populate the left/right image dropdowns.
      - Load and display images as QPixmap in two side-by-side QLabel panels.
      - Forward user interactions (mode switches, parameter changes) to AppManager.
      - Provide getter methods (_get_*) so AppManager can read current parameter values
        without needing direct access to the widget objects.

    Args:
        images_dir : Path to the folder containing the stereo images.
        w, h       : Unused legacy size hints (kept for API compatibility).
    """

    # Image file extensions recognised when scanning the images folder
    _IMG_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".pgm", ".ppm", ".tiff", ".tif"}

    def __init__(self, images_dir: str = "Images", w=480, h=360):
        super().__init__()
        self.setWindowTitle("Computer Vision")
        self.images_dir = images_dir
        self.left_img  = None   # current left image as BGR uint8 NumPy array
        self.right_img = None   # current right image as BGR uint8 NumPy array
        self.show_features = False
        self.display_mode  = "original"

        self.setup_menu()
        self._setup_widgets(w, h)
        self._setup_layouts()

        # AppManager is created after widgets exist so it can read their values immediately
        self.manager = AppManager(self)
        self.load_images()

    # ------------------------------------------------------------------
    # Image folder scanning
    # ------------------------------------------------------------------

    def _scan_images(self) -> list[str]:
        """Scan images_dir and return all image filenames sorted alphabetically.

        Only files whose extension is in _IMG_EXTENSIONS are included.
        Returns an empty list (and logs an error) if the folder is not found.
        """
        try:
            files = sorted(
                f for f in os.listdir(self.images_dir)
                if os.path.splitext(f)[1].lower() in self._IMG_EXTENSIONS
            )
        except FileNotFoundError:
            logger.error("_scan_images: folder not found: %s", self.images_dir)
            return []
        logger.info("_scan_images: found %d image(s) in '%s'", len(files), self.images_dir)
        return files

    # ------------------------------------------------------------------
    # Setup — called once during __init__
    # ------------------------------------------------------------------

    def setup_menu(self):
        """Create the menu bar with File → Load Images / Clear actions."""
        self.menu_bar = QMenuBar(self)
        file_menu = QMenu("File", self)
        load_action  = QAction("Load Images", self)
        clear_action = QAction("Clear", self)
        file_menu.addAction(load_action)
        file_menu.addAction(clear_action)
        self.menu_bar.addMenu(file_menu)
        load_action.triggered.connect(self.load_images)
        clear_action.triggered.connect(self.clear)

    def _setup_widgets(self, width, height):
        """Instantiate all widgets and connect their signals.

        Widgets are created here but not placed into a layout yet —
        that happens in _setup_layouts().
        """

        # --- Image display panels ---
        # QLabel with SizePolicy.Ignored so they stretch to fill available space.
        # The actual image is scaled to fit inside the label in _set_pixmap().
        self.left_widget  = QLabel()
        self.right_widget = QLabel()
        self.left_widget.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.right_widget.setAlignment(Qt.AlignLeft  | Qt.AlignVCenter)
        self.left_widget.setMinimumSize(500, 500)
        self.right_widget.setMinimumSize(500, 500)
        self.left_widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.right_widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)

        # --- Image selection dropdowns ---
        # Both dropdowns list all images from images_dir alphabetically.
        # Changing either dropdown triggers _on_pair_selected → load_images().
        self._image_files: list[str] = self._scan_images()
        self.left_combo  = QComboBox()
        self.right_combo = QComboBox()
        for fname in self._image_files:
            self.left_combo.addItem(fname)
            self.right_combo.addItem(fname)
        # Default selection: first file for left, second file for right
        if len(self._image_files) > 1:
            self.right_combo.setCurrentIndex(1)
        self.left_combo.currentIndexChanged.connect(self._on_pair_selected)
        self.right_combo.currentIndexChanged.connect(self._on_pair_selected)

        # --- Corners input ---
        # Maximum number of Shi-Tomasi corners to detect per image.
        # Increasing this gives more keypoints and potentially more matches,
        # but also increases computation time.
        self.max_corners_input = QLineEdit("500")
        self.max_corners_input.setFixedWidth(60)
        self.max_corners_input.setValidator(QIntValidator(1, 50000, self))

        # --- Matches input ---
        # Maximum number of SSD matches to draw (does not affect detection,
        # only how many lines are rendered in Matches mode).
        self.max_matches_input = QLineEdit("200")
        self.max_matches_input.setFixedWidth(60)
        self.max_matches_input.setValidator(QIntValidator(1, 10000, self))
        self._last_max_matches = 200

        # --- Alpha input ---
        # Opacity of the match lines drawn in Matches mode.
        # 0.0 = invisible, 1.0 = fully opaque.
        # Applied via alpha blending: result = alpha * lines + (1-alpha) * image.
        self.alpha_input = QLineEdit("0.5")
        self.alpha_input.setFixedWidth(60)
        self.alpha_input.setValidator(QDoubleValidator(0.0, 1.0, 2, self))

        # --- RANSAC threshold input ---
        # Sampson distance (pixels) below which a match is counted as an inlier.
        # A match is an inlier when: sampson_distance(F, x1, x2) < threshold^2
        # Recommended range: 1.0 – 3.0 px.  Values below 1.0 are too strict for
        # integer-coordinate keypoints and will produce almost no inliers.
        self.ransac_threshold_input = QLineEdit("2.0")
        self.ransac_threshold_input.setFixedWidth(60)
        self.ransac_threshold_input.setValidator(QDoubleValidator(0.1, 100.0, 2, self))

        # --- RANSAC iterations input ---
        # How many times RANSAC samples a new random subset and estimates F.
        # More iterations → higher chance of finding a clean (outlier-free) sample
        # → more accurate fundamental matrix F.
        self.ransac_iterations_input = QLineEdit("200")
        self.ransac_iterations_input.setFixedWidth(60)
        self.ransac_iterations_input.setValidator(QIntValidator(1, 5000, self))

        # --- Display mode radio buttons ---
        # Exactly one mode is active at a time.  Switching a radio button calls
        # _on_control_changed → manager.handle_control_change().
        self.radio_trace    = QRadioButton("Edges")      # Canny edge detection
        self.radio_features = QRadioButton("Features")   # Shi-Tomasi corners
        self.radio_matches  = QRadioButton("Matches")    # SSD stereo matching
        self.radio_epipolar = QRadioButton("Epipolar")   # Fundamental matrix + epipolar lines

        # --- Remove Extrema checkbox ---
        # When checked, disparity outliers are removed from the match list using
        # the IQR (Interquartile Range) method before drawing in Matches mode.
        self.checkbox_remove_extrema = QCheckBox("Remove Extrema")
        self.checkbox_remove_extrema.setChecked(False)

        # --- Scrollable log panel (footer) ---
        # Read-only QTextEdit that shows all vision.* log messages in real time.
        # Messages from logging.WARNING and above are shown in red.
        self.log_panel = QTextEdit()
        self.log_panel.setReadOnly(True)
        self.log_panel.setFixedHeight(120)
        self.log_panel.setLineWrapMode(QTextEdit.NoWrap)
        log_font = QFont("Courier")
        log_font.setPointSize(9)
        self.log_panel.setFont(log_font)
        self.log_panel.setPlaceholderText("Log output will appear here…")

        # Attach the custom Qt log handler to the root vision logger.
        # All vision.* sub-loggers (vision.gui, vision.manager, vision.features, …)
        # inherit from this root logger, so their messages all appear here.
        handler = _QtLogHandler(self.log_panel)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(name)s [%(levelname)s] %(message)s",
            datefmt="%H:%M:%S",
        ))
        logging.getLogger("vision").addHandler(handler)

        # --- Connect all control signals to handle_control_change ---
        # Any change to a radio button, checkbox or input field triggers a full
        # redraw via AppManager.handle_control_change().
        self.radio_trace.toggled.connect(self._on_control_changed)
        self.radio_features.toggled.connect(self._on_control_changed)
        self.radio_matches.toggled.connect(self._on_control_changed)
        self.radio_epipolar.toggled.connect(self._on_control_changed)
        self.checkbox_remove_extrema.stateChanged.connect(self._on_control_changed)
        self.max_corners_input.returnPressed.connect(self._on_control_changed)
        self.max_matches_input.returnPressed.connect(self._on_control_changed)
        self.alpha_input.returnPressed.connect(self._on_control_changed)
        self.ransac_threshold_input.returnPressed.connect(self._on_control_changed)
        self.ransac_iterations_input.returnPressed.connect(self._on_control_changed)

    def _setup_layouts(self):
        """Arrange all widgets into the main vertical layout.

        Visual structure (top → bottom):
            [  left image  |  right image  ]   ← stretch = 1 (takes remaining space)
            [  Left: ▾  Right: ▾           ]   ← image pair dropdowns
            [  Corners:  Matches:  Alpha:  ]   ← algorithm parameter inputs
            [  RANSAC Thresh:  RANSAC Iter: ]  ← RANSAC-specific inputs
            [  Edges  Features  Matches  Epipolar  Remove Extrema ]
            [  scrollable log panel         ]   ← fixed height 120 px
        """
        # Row 0: side-by-side image display panels
        imgs = QHBoxLayout()
        imgs.setSpacing(0)
        imgs.addWidget(self.left_widget,  stretch=1)
        imgs.addWidget(self.right_widget, stretch=1)

        # Row 1: image file selection dropdowns
        pair_row = QHBoxLayout()
        pair_row.setAlignment(Qt.AlignHCenter)
        pair_row.setSpacing(8)
        pair_row.addWidget(QLabel("Left:"))
        pair_row.addWidget(self.left_combo)
        pair_row.addWidget(QLabel("Right:"))
        pair_row.addWidget(self.right_combo)

        # Row 2: corner / match / alpha parameters
        input_row = QHBoxLayout()
        input_row.setAlignment(Qt.AlignHCenter)
        input_row.setSpacing(8)
        lbl_corners = QLabel("Corners:")
        lbl_corners.setFixedWidth(60)
        input_row.addWidget(lbl_corners)
        input_row.addWidget(self.max_corners_input)
        lbl_matches = QLabel("Matches:")
        lbl_matches.setFixedWidth(60)
        input_row.addWidget(lbl_matches)
        input_row.addWidget(self.max_matches_input)
        lbl_alpha = QLabel("Alpha:")
        lbl_alpha.setFixedWidth(50)
        input_row.addWidget(lbl_alpha)
        input_row.addWidget(self.alpha_input)

        # Row 3: RANSAC parameters
        ransac_row = QHBoxLayout()
        ransac_row.setAlignment(Qt.AlignHCenter)
        ransac_row.setSpacing(8)
        lbl_thr = QLabel("RANSAC Thresh:")
        lbl_thr.setFixedWidth(110)
        ransac_row.addWidget(lbl_thr)
        ransac_row.addWidget(self.ransac_threshold_input)
        lbl_iter = QLabel("RANSAC Iter:")
        lbl_iter.setFixedWidth(90)
        ransac_row.addWidget(lbl_iter)
        ransac_row.addWidget(self.ransac_iterations_input)

        # Row 4: display mode radio buttons + Remove Extrema checkbox
        radio_layout = QHBoxLayout()
        radio_layout.setAlignment(Qt.AlignHCenter)
        radio_layout.setSpacing(12)
        radio_layout.addWidget(self.radio_trace)
        radio_layout.addWidget(self.radio_features)
        radio_layout.addWidget(self.radio_matches)
        radio_layout.addWidget(self.radio_epipolar)
        radio_layout.addWidget(self.checkbox_remove_extrema)

        # Assemble the main vertical layout
        layout = QVBoxLayout(self)
        layout.setMenuBar(self.menu_bar)
        layout.addLayout(imgs, stretch=1)
        layout.addLayout(pair_row)
        layout.addLayout(input_row)
        layout.addLayout(ransac_row)
        layout.addLayout(radio_layout)
        layout.addWidget(self.log_panel)

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def resizeEvent(self, event):
        """Re-scale both image pixmaps whenever the window is resized.

        QTimer.singleShot(0, ...) defers the pixmap update to the next event
        loop iteration so the QLabel has already adopted its new size by then.
        """
        super().resizeEvent(event)
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, lambda: self._set_pixmap(self.left_widget,  self.left_img))
        QTimer.singleShot(0, lambda: self._set_pixmap(self.right_widget, self.right_img))
        self.manager.handle_control_change()

    def _on_control_changed(self, *args, **kwargs):
        """Called whenever any radio button, checkbox or input field changes.

        Delegates all logic to AppManager which decides what to recompute and display.
        """
        self.manager.handle_control_change()

    def _on_pair_selected(self, _index: int = 0) -> None:
        """Called when either the left or right image dropdown changes.

        Reloads both images and triggers a full redraw via load_images().
        """
        self.load_images()

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def load_images(self):
        """Load the images currently selected in the left/right dropdowns.

        Reads the filenames from both QComboBox widgets, loads the images
        from disk as BGR NumPy arrays, displays them, and notifies AppManager
        to recompute the current display mode from scratch.
        """
        left_name  = self.left_combo.currentText()
        right_name = self.right_combo.currentText()
        if left_name:
            self.left_img = self._load_image(os.path.join(self.images_dir, left_name))
            self._set_pixmap(self.left_widget, self.left_img)
        if right_name:
            self.right_img = self._load_image(os.path.join(self.images_dir, right_name))
            self._set_pixmap(self.right_widget, self.right_img)
        self.manager.handle_control_change()

    def clear(self):
        """Reset both image panels and all state to defaults."""
        self.left_img = self.right_img = None
        self.show_features = False
        self.radio_features.setChecked(False)
        self.left_widget.clear()
        self.right_widget.clear()
        self.max_corners_input.setText("500")

    # ------------------------------------------------------------------
    # Parameter getters — used by AppManager to read current input values
    # ------------------------------------------------------------------

    def _get_max_corners(self) -> int:
        """Return the maximum number of corners to detect (default 500)."""
        try:
            val = int(self.max_corners_input.text())
            return val if val > 0 else 500
        except Exception:
            return 500

    def _get_max_matches(self) -> int:
        """Return the maximum number of matches to draw (default 200)."""
        try:
            val = int(self.max_matches_input.text())
            return val if val > 0 else 200
        except Exception:
            return 200

    def _get_alpha(self) -> float:
        """Return the match line opacity in [0.0, 1.0] (default 0.5)."""
        try:
            val = float(self.alpha_input.text())
            return min(max(val, 0.0), 1.0)
        except Exception:
            return 0.5

    def _get_ransac_threshold(self) -> float:
        """Return the RANSAC Sampson distance threshold in pixels (default 2.0)."""
        try:
            val = float(self.ransac_threshold_input.text())
            return max(0.1, val)
        except Exception:
            return 2.0

    def _get_ransac_iterations(self) -> int:
        """Return the number of RANSAC iterations (default 200)."""
        try:
            val = int(self.ransac_iterations_input.text())
            return max(1, val)
        except Exception:
            return 200

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_image(self, path: str):
        """Load an image from disk and return it as a BGR uint8 NumPy array.

        Returns None and logs an error if the file cannot be read.
        cv2.IMREAD_COLOR ensures the result is always a 3-channel BGR array,
        even for grayscale formats like PGM.
        """
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            logger.error("_load_image: file not found or unreadable: %s", path)
            return None
        logger.debug("_load_image: loaded '%s'  shape=%s", path, img.shape)
        return img

    def _set_pixmap(self, label: QLabel, img) -> None:
        """Convert a BGR NumPy array to a QPixmap and display it in a QLabel.

        Steps:
          1. Convert BGR → RGB so Qt displays colours correctly.
          2. Wrap the raw bytes in a QImage (no copy, zero overhead).
          3. Scale the QPixmap to fit inside the label while keeping aspect ratio.

        The .copy() on QImage is necessary because QImage holds a pointer to the
        NumPy buffer — without it the image could be garbage-collected while Qt
        is still rendering it.
        """
        if img is None:
            label.setPixmap(QPixmap())
            return

        # cv2 stores images in BGR order; Qt expects RGB for Format_RGB888
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg   = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg.copy())

        # Scale to the current label size, preserving the original aspect ratio
        scaled_pixmap = pixmap.scaled(
            label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        label.setPixmap(scaled_pixmap)
