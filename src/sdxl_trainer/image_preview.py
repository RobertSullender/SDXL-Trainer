"""Compact dataset preview and full-resolution image viewer."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractSlider, QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QSizePolicy, QVBoxLayout,
)


class ImagePreview(QPushButton):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("datasetImagePreview")
        self.setAutoDefault(False)
        self.setAccessibleName("Enlarge selected image")
        self.setMinimumSize(360, 240)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

        self.image = QLabel()
        self.image.setObjectName("datasetPreviewImage")
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.image.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(9, 9, 9, 9)
        layout.addWidget(self.image)
        self.set_image(QPixmap())

    def set_image(self, pixmap):
        self._pixmap = pixmap
        available = not pixmap.isNull()
        self.setEnabled(available)
        self.setCursor(Qt.CursorShape.PointingHandCursor if available else Qt.CursorShape.ArrowCursor)
        self.setToolTip("Click to enlarge the processed image." if available else "")
        self._update_image()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_image()

    def _update_image(self):
        if self._pixmap.isNull():
            self.image.setText("Import images to see the exact training crop")
            return
        bounds = self.size() - QSize(18, 18)
        self.image.setPixmap(self._pixmap.scaled(
            bounds, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
        ))


class ImageViewer(QDialog):
    def __init__(self, filenames, index, pixmap, load_image, parent):
        super().__init__(parent)
        self._filenames = filenames
        self._index = index
        self._last_viewed_index = index
        self._pixmap = pixmap
        self._load_image = load_image
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)

        self.view = QScrollArea()
        self.view.setObjectName("datasetImageViewer")
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image = QLabel()
        self.image.setObjectName("datasetViewerImage")
        self.view.setWidget(self.image)

        self.actual_size = QCheckBox("Actual Size (100%)")
        self.actual_size.setToolTip("Show one screen pixel per image pixel. Scroll to inspect the full image.")
        self.actual_size.toggled.connect(self._set_zoom)
        self.previous_button = QPushButton("Previous")
        self.previous_button.setToolTip("Previous image (Left arrow)")
        self.previous_button.clicked.connect(lambda: self._navigate(-1))
        self.next_button = QPushButton("Next")
        self.next_button.setToolTip("Next image (Right arrow)")
        self.next_button.clicked.connect(lambda: self._navigate(1))
        self.position_label = QLabel()
        self.position_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)

        controls = QHBoxLayout()
        controls.addWidget(self.actual_size)
        controls.addStretch()
        controls.addWidget(self.previous_button)
        controls.addWidget(self.position_label)
        controls.addWidget(self.next_button)
        controls.addStretch()
        controls.addWidget(buttons)
        layout = QVBoxLayout(self)
        layout.addWidget(self.view, 1)
        layout.addLayout(controls)

        self._shortcut("Left", lambda: self._navigate(-1))
        self._shortcut("Right", lambda: self._navigate(1))
        horizontal = self.view.horizontalScrollBar()
        vertical = self.view.verticalScrollBar()
        step_back = QAbstractSlider.SliderAction.SliderSingleStepSub
        step_forward = QAbstractSlider.SliderAction.SliderSingleStepAdd
        self._shortcut("Shift+Left", lambda: horizontal.triggerAction(step_back))
        self._shortcut("Shift+Right", lambda: horizontal.triggerAction(step_forward))
        self._shortcut("Up", lambda: vertical.triggerAction(step_back))
        self._shortcut("Down", lambda: vertical.triggerAction(step_forward))
        self.resize(parent.screen().availableGeometry().size() * 0.9)
        self._set_zoom(False)
        self._update_navigation()
        self.view.viewport().installEventFilter(self)

    def _shortcut(self, key, callback):
        shortcut = QShortcut(QKeySequence(key), self)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.activated.connect(callback)

    @property
    def last_viewed_index(self):
        return self._last_viewed_index

    def _navigate(self, offset):
        index = self._index + offset
        if 0 <= index < len(self._filenames):
            self._pixmap = self._load_image(index)
            self._index = index
            if not self._pixmap.isNull():
                self._last_viewed_index = index
            self._update_navigation()
            self._update_image()
            self.view.horizontalScrollBar().setValue(0)
            self.view.verticalScrollBar().setValue(0)

    def _update_navigation(self):
        filename = self._filenames[self._index]
        title = filename if self._pixmap.isNull() else f"{filename} · {self._pixmap.width()} × {self._pixmap.height()}"
        self.setWindowTitle(title)
        self.position_label.setText(f"{self._index + 1:,} / {len(self._filenames):,}")
        self.previous_button.setEnabled(self._index > 0)
        self.next_button.setEnabled(self._index + 1 < len(self._filenames))

    def _set_zoom(self, actual_size):
        policy = Qt.ScrollBarPolicy.ScrollBarAsNeeded if actual_size else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        self.view.setHorizontalScrollBarPolicy(policy)
        self.view.setVerticalScrollBarPolicy(policy)
        self._update_image()

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.Resize, QEvent.Type.DevicePixelRatioChange):
            self._update_image()
        return super().eventFilter(watched, event)

    def _update_image(self):
        if self._pixmap.isNull():
            self.image.setText(f"Could not open {self._filenames[self._index]}")
            self.image.adjustSize()
            return
        viewport = self.view.viewport()
        ratio = viewport.devicePixelRatioF()
        if self.actual_size.isChecked():
            displayed = QPixmap(self._pixmap)
        else:
            displayed = self._pixmap.scaled(
                viewport.size() * ratio, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
            )
        displayed.setDevicePixelRatio(ratio)
        self.image.setPixmap(displayed)
        self.image.resize(displayed.deviceIndependentSize().toSize())
