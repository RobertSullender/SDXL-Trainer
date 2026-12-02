"""Review source crops and their SDXL bucket previews before importing."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import chain
from pathlib import Path
import uuid

from PIL import Image
from PySide6.QtCore import QEvent, QPointF, QRectF, QSignalBlocker, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView, QLabel,
    QPushButton, QScrollArea, QSlider, QSpinBox, QSplitter, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from .captioning import CaptionCancelled, CaptionConfig, CaptionError, CaptionServer
from .dataset import (
    BUCKETS, ApprovedCrop, CropSource, crop_requires_upscaling, crop_training_preview,
    load_crop_preview, nearest_bucket, _inspect_crop_source,
)
from .widgets import Task


def _image_pixmap(image):
    return QPixmap.fromImage(QImage(
        image.tobytes(), image.width, image.height, image.width * 3, QImage.Format.Format_RGB888,
    ).copy())


class _ImageCanvas(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(190, 180)
        self.pixmap = QPixmap()
        self.backdrop = 10

    def set_backdrop(self, value):
        self.backdrop = value
        self.update()

    def set_pixmap(self, pixmap):
        self.pixmap = pixmap
        self.update()

    def image_rect(self):
        bounds = QRectF(self.rect()).adjusted(8, 8, -8, -8)
        if self.pixmap.isNull():
            return QRectF()
        scale = min(bounds.width() / self.pixmap.width(), bounds.height() / self.pixmap.height())
        rect = QRectF(0, 0, self.pixmap.width() * scale, self.pixmap.height() * scale)
        rect.moveCenter(bounds.center())
        return rect

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(self.backdrop, self.backdrop, self.backdrop))
        if not self.pixmap.isNull():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            self.draw_image(painter, self.image_rect())

    def draw_image(self, painter, rect):
        painter.drawPixmap(rect, self.pixmap, QRectF(self.pixmap.rect()))


class _CropCanvas(_ImageCanvas):
    box_changed = Signal(tuple)

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setAccessibleName("Source image crop")
        self.setToolTip("Drag an edge or corner to resize, drag inside to move, or draw outside the crop.")
        self.box = (0, 0, 0, 0)
        self.source_size = (0, 0)
        self._dimmed = QPixmap()
        self._drag = None

    def set_source(self, pixmap, size=(0, 0)):
        self._drag = None
        self.unsetCursor()
        self.source_size = size
        self._dimmed = QPixmap.fromImage(pixmap.toImage().convertToFormat(QImage.Format.Format_Grayscale8))
        super().set_pixmap(pixmap)

    def set_box(self, box):
        self.box = box
        self.update()

    def _crop_rect(self, rect):
        left, top, right, bottom = self.box
        scale_x = rect.width() / self.source_size[0]
        scale_y = rect.height() / self.source_size[1]
        return QRectF(
            rect.x() + left * scale_x, rect.y() + top * scale_y,
            (right - left) * scale_x, (bottom - top) * scale_y,
        )

    def draw_image(self, painter, rect):
        crop = self._crop_rect(rect)
        painter.drawPixmap(rect, self._dimmed, QRectF(self._dimmed.rect()))
        painter.fillRect(rect, QColor(0, 0, 0, 115))
        painter.save()
        painter.setClipRect(crop)
        super().draw_image(painter, rect)
        painter.restore()
        highlight = QColor("#b69aff")
        painter.setPen(QPen(highlight, 2))
        painter.drawRect(crop)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(highlight)
        for point in (crop.topLeft(), crop.topRight(), crop.bottomLeft(), crop.bottomRight()):
            painter.drawRect(QRectF(point.x() - 3, point.y() - 3, 6, 6))

    def _hit(self, pos):
        rect = self.image_rect()
        crop = self._crop_rect(rect)
        if crop.adjusted(-7, -7, 7, 7).contains(pos):
            dx = (abs(pos.x() - crop.left()), abs(pos.x() - crop.right()))
            dy = (abs(pos.y() - crop.top()), abs(pos.y() - crop.bottom()))
            x = (-1 if dx[0] <= dx[1] else 1) if min(dx) <= 7 else 0
            y = (-1 if dy[0] <= dy[1] else 1) if min(dy) <= 7 else 0
            return x, y
        return "new" if rect.contains(pos) else None

    def _source_point(self, pos):
        rect = self.image_rect()
        return (
            round((pos.x() - rect.x()) * self.source_size[0] / rect.width()),
            round((pos.y() - rect.y()) * self.source_size[1] / rect.height()),
        )

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.pixmap.isNull():
            return super().mousePressEvent(event)
        handle = self._hit(event.position())
        if handle is not None:
            self._drag = handle, self._source_point(event.position()), self.box
            event.accept()

    def mouseMoveEvent(self, event):
        if self.pixmap.isNull():
            return
        if self._drag is None:
            handle = self._hit(event.position())
            cursors = {
                "new": Qt.CursorShape.CrossCursor, (0, 0): Qt.CursorShape.SizeAllCursor,
                (-1, 0): Qt.CursorShape.SizeHorCursor, (1, 0): Qt.CursorShape.SizeHorCursor,
                (0, -1): Qt.CursorShape.SizeVerCursor, (0, 1): Qt.CursorShape.SizeVerCursor,
                (-1, -1): Qt.CursorShape.SizeFDiagCursor, (1, 1): Qt.CursorShape.SizeFDiagCursor,
                (-1, 1): Qt.CursorShape.SizeBDiagCursor, (1, -1): Qt.CursorShape.SizeBDiagCursor,
            }
            self.setCursor(cursors.get(handle, Qt.CursorShape.ArrowCursor))
            return
        handle, (start_x, start_y), (left, top, right, bottom) = self._drag
        x, y = self._source_point(event.position())
        dx, dy = x - start_x, y - start_y
        width, height = self.source_size
        if handle == "new":
            left = max(0, min(min(start_x, x), width - 1))
            top = max(0, min(min(start_y, y), height - 1))
            right = min(width, max(start_x, x, left + 1))
            bottom = min(height, max(start_y, y, top + 1))
        elif handle == (0, 0):
            dx = max(-left, min(dx, width - right))
            dy = max(-top, min(dy, height - bottom))
            left, top, right, bottom = left + dx, top + dy, right + dx, bottom + dy
        else:
            edge_x, edge_y = handle
            if edge_x < 0:
                left = max(0, min(left + dx, right - 1))
            elif edge_x > 0:
                right = min(width, max(right + dx, left + 1))
            if edge_y < 0:
                top = max(0, min(top + dy, bottom - 1))
            elif edge_y > 0:
                bottom = min(height, max(bottom + dy, top + 1))
        box = left, top, right, bottom
        if box != self.box:
            self.set_box(box)
            self.box_changed.emit(box)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._drag is not None:
            self.mouseMoveEvent(event)
            self._drag = None
            event.accept()
        else:
            super().mouseReleaseEvent(event)


@dataclass
class _ReviewImage:
    source: CropSource
    box: tuple[int, int, int, int]
    fit: str
    background: str
    bucket: tuple[int, int] | None = None
    status: str = "Pending"
    error: str = ""
    key: str = ""
    draft_name: str = ""

    @property
    def crop_size(self):
        left, top, right, bottom = self.box
        return right - left, bottom - top


class CropReviewDialog(QDialog):
    def __init__(self, sources: Iterable[CropSource], fit: str, background: str, *, allow_upscale: bool,
                 caption_config: CaptionConfig | None = None, parent=None,
                 session_state: dict | None = None, save_callback=None):
        super().__init__(parent)
        self.setWindowTitle("Review crops before import")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self._fit = fit
        self._background = background
        self._allow_upscale = allow_upscale
        self._save_callback = save_callback
        self._session_id = session_state["session_id"] if session_state is not None else uuid.uuid4().hex
        self._resume_current = session_state.get("current") if session_state is not None else None
        if session_state is not None:
            self._fit = session_state["fit"]
            self._background = session_state["background"]
            self._allow_upscale = session_state["allow_upscale"]
            self._images = [_ReviewImage(
                CropSource(Path(row["source"]["path"]), row["source"]["width"], row["source"]["height"],
                           tuple(row["source"]["identity"])), tuple(row["box"]),
                row.get("fit", self._fit) if save_callback is None else self._fit,
                row.get("background", self._background) if save_callback is None else self._background,
                None if row["bucket"] is None else tuple(row["bucket"]), row["status"], key=row["id"],
                draft_name=row.get("draft_name", "") if save_callback is None else "",
            ) for row in session_state["rows"]]
        else:
            self._images = [_ReviewImage(source, (0, 0, *source.size), fit, background, key=uuid.uuid4().hex)
                            for source in sources]
        self._items = []
        self._current: int | None = None
        self._source_image = None
        self._source_full_resolution = False
        self._preview_ready = False
        self._caption_config = replace(caption_config) if caption_config is not None else None
        self._suggestion_task = None
        self._suggestion_results = None
        self._suggestion_auto_approve = False
        self._suggestion_error = ""
        self._close_after_suggestion = False
        self.enlarged_dialog = None
        self._enlarged_save_status = None
        self._last_saved_state = None
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(350)
        self._save_timer.timeout.connect(self._autosave)
        self._zoom_timer = QTimer(self)
        self._zoom_timer.setSingleShot(True)
        self._zoom_timer.timeout.connect(self._set_zoom)

        layout = QVBoxLayout(self)
        splitter = QSplitter()
        self._splitter = splitter
        layout.addWidget(splitter, 1)
        left = QWidget()
        list_layout = QVBoxLayout(left)
        list_layout.setContentsMargins(0, 0, 0, 0)
        self.image_list = QTreeWidget()
        self.image_list.setObjectName("cropReviewImages")
        draft_review = bool(self._images and self._images[0].draft_name)
        self.image_list.setHeaderLabels(["Draft images" if draft_review else "Source images", "Review"])
        self.image_list.setUniformRowHeights(True)
        self.image_list.setItemsExpandable(False)
        self.image_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.image_list.setToolTip("Ctrl-click or Shift-click to select images for a batch action.")
        self.image_list.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.image_list.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.image_list.header().setStretchLastSection(False)
        self.image_list.header().resizeSection(1, 92)
        self.image_list.setMinimumWidth(225)
        list_layout.addWidget(self.image_list, 1)
        self.match_button = self._button("Select Matching Size", self._select_matching)
        self.match_button.setToolTip("Select pending images with the same source width and height as the current image.")
        self.skip_selected_button = self._button("Skip Selected", self._skip_selected)
        list_layout.addWidget(self.match_button)
        list_layout.addWidget(self.skip_selected_button)
        splitter.addWidget(left)

        panel = QWidget()
        self._preview_panel = panel
        controls = QVBoxLayout(panel)
        controls.setContentsMargins(8, 0, 0, 0)
        previews = QHBoxLayout()
        self.source_canvas = _CropCanvas()
        self.final_canvas = _ImageCanvas()
        self.final_canvas.setAccessibleName("Final training preview")
        for title, canvas in (("Source image and crop", self.source_canvas), ("Final training preview", self.final_canvas)):
            column_widget = QWidget()
            column = QVBoxLayout(column_widget)
            column.setContentsMargins(0, 0, 0, 0)
            column.addWidget(QLabel(title))
            if canvas is self.source_canvas:
                self.source_scroll = QScrollArea()
                self.source_scroll.setWidgetResizable(True)
                self.source_scroll.setWidget(canvas)
                self.source_scroll.setAccessibleName("Scrollable source crop")
                self.source_scroll.viewport().installEventFilter(self)
                column.addWidget(self.source_scroll, 1)
            else:
                column.addWidget(canvas, 1)
            previews.addWidget(column_widget, 1)
            if canvas is self.final_canvas:
                self._final_preview_widget = column_widget
        controls.addLayout(previews, 1)

        display = QHBoxLayout()
        self.enlarge_button = self._button("Enlarge Crop", self._enlarge_crop)
        self.enlarge_button.setToolTip("Open a larger interactive crop editor. Esc returns to this review.")
        display.addWidget(self.enlarge_button)
        display.addWidget(QLabel("Zoom"))
        self.zoom_choice = QComboBox()
        for label, value in (("Fit", 0), ("150%", 1.5), ("200%", 2), ("400%", 4), ("Source pixels", "actual")):
            self.zoom_choice.addItem(label, value)
        self.zoom_choice.setToolTip("Zoom the source crop for detail work. Use the scroll bars to pan. Source pixels loads the original resolution.")
        self.zoom_choice.currentIndexChanged.connect(self._set_zoom)
        display.addWidget(self.zoom_choice)
        display.addWidget(QLabel("Display backdrop"))
        self.backdrop_slider = QSlider(Qt.Orientation.Horizontal)
        self.backdrop_slider.setObjectName("cropReviewBackdrop")
        self.backdrop_slider.setRange(0, 255)
        self.backdrop_slider.setValue(session_state.get("backdrop", 10) if session_state is not None else 10)
        self.backdrop_slider.setToolTip("Display-only gray backdrop. Does not change the image or training fill color.")
        display.addWidget(self.backdrop_slider, 1)
        self.reset_backdrop_button = self._button("Reset Backdrop", lambda: self.backdrop_slider.setValue(10))
        display.addWidget(self.reset_backdrop_button)
        self.backdrop_slider.valueChanged.connect(self._set_backdrop)
        self._set_backdrop(self.backdrop_slider.value())
        controls.addLayout(display)

        geometry = QHBoxLayout()
        self.crop_width = QSpinBox()
        self.crop_height = QSpinBox()
        for title, spin in (("Width", self.crop_width), ("Height", self.crop_height)):
            label = QLabel(title)
            label.setBuddy(spin)
            spin.setAccessibleName(f"Crop {title.lower()} in source pixels")
            spin.setObjectName(f"cropReview{title}")
            spin.setToolTip("Adjust the crop by one source pixel. Drag the rectangle to change its position.")
            spin.setMinimum(1)
            spin.setSingleStep(1)
            spin.setKeyboardTracking(False)
            geometry.addWidget(label)
            geometry.addWidget(spin)
        self.reset_button = self._button("Reset Crop", self._reset_crop)
        geometry.addWidget(self.reset_button)
        geometry.addStretch()
        controls.addLayout(geometry)

        bucket_row = QHBoxLayout()
        self.bucket_choice = QComboBox()
        self.bucket_choice.setObjectName("cropReviewBucket")
        self.bucket_choice.addItem("Auto · Nearest bucket")
        for width, height in BUCKETS:
            self.bucket_choice.addItem(f"{width} × {height}", (width, height))
        label = QLabel("Target bucket")
        label.setBuddy(self.bucket_choice)
        self.bucket_choice.setAccessibleName("Target bucket")
        bucket_row.addWidget(label)
        bucket_row.addWidget(self.bucket_choice)
        self.reload_source_button = self._button("Reload Source", self._reload_source)
        self.reload_source_button.setToolTip("Re-read the original file, reset this crop, and return this image to Pending.")
        bucket_row.addWidget(self.reload_source_button)
        bucket_row.addStretch()
        controls.addLayout(bucket_row)
        self.detail = QLabel()
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setWordWrap(True)
        self.detail.setMinimumHeight(self.detail.fontMetrics().lineSpacing() * 2)
        controls.addWidget(self.detail)

        suggestions = QHBoxLayout()
        self.suggest_button = self._button("Suggest Watermark Crops", self._suggest_crop)
        self.suggest_button.setObjectName("suggestWatermarkCrop")
        self.cancel_suggestion_button = self._button("Cancel Suggestions", self._cancel_suggestion)
        self.cancel_suggestion_button.setEnabled(False)
        suggestions.addWidget(self.suggest_button)
        suggestions.addWidget(self.cancel_suggestion_button)
        suggestions.addStretch()
        controls.addLayout(suggestions)
        self.auto_approve_suggestions = QCheckBox("Auto-Approve Suggestions")
        self.auto_approve_suggestions.setToolTip(
            "Approve valid suggestions automatically. Images requiring upscaling stay pending when upscaling is off. "
            "Confirm the approved crops to apply them to the dataset."
        )
        controls.addWidget(self.auto_approve_suggestions)
        self._suggestion_hint = (
            "Vision crop suggestions are experimental. Review the crop before approving it."
            if caption_config is not None else "Configure a local vision model in Caption settings to suggest crops."
        )
        self.suggestion_status = QLabel(self._suggestion_hint)
        self.suggestion_status.setTextFormat(Qt.TextFormat.PlainText)
        self.suggestion_status.setWordWrap(True)
        self.suggestion_status.setObjectName("muted")
        controls.addWidget(self.suggestion_status)

        actions = QHBoxLayout()
        self.approve_button = self._button("Approve Image", self._approve_image)
        self.approve_selected_button = self._button("Apply Crop and Approve Selected", self._approve_selected)
        self.approve_selected_button.setToolTip("Select images of the same size, then adjust the displayed crop before applying it.")
        self.skip_button = self._button("Skip Image", self._skip_image)
        for button in (self.approve_button, self.approve_selected_button, self.skip_button):
            actions.addWidget(button)
        controls.addLayout(actions)
        splitter.addWidget(panel)
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, False)
        splitter.setSizes([265, 850])
        splitter.setStretchFactor(1, 1)

        footer = QHBoxLayout()
        self.summary = QLabel()
        footer.addWidget(self.summary, 1)
        self.save_button = self._button("Save Progress", self._save_explicitly)
        self.save_button.setVisible(save_callback is not None)
        footer.addWidget(self.save_button)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        if save_callback is not None:
            buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Save and Close")
        self.import_button = buttons.addButton("Import Approved Images", QDialogButtonBox.ButtonRole.AcceptRole)
        self.import_button.setObjectName("primary")
        self.import_button.setAutoDefault(False)
        self.import_button.setDefault(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        footer.addWidget(buttons)
        layout.addLayout(footer)
        self.save_status = QLabel("Crop choices are saved automatically." if save_callback is not None else "")
        self.save_status.setTextFormat(Qt.TextFormat.PlainText)
        self.save_status.setWordWrap(True)
        layout.addWidget(self.save_status)

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._refresh_preview)
        self.crop_width.valueChanged.connect(self._resize_crop)
        self.crop_height.valueChanged.connect(self._resize_crop)
        self.source_canvas.box_changed.connect(self._set_box)
        self.bucket_choice.currentIndexChanged.connect(self._set_bucket)
        self.image_list.currentItemChanged.connect(self._show_item)
        self.image_list.itemSelectionChanged.connect(self._update_actions)
        self._populate()
        self.resize(self.screen().availableGeometry().size() * 0.93)

    @staticmethod
    def _button(text, callback):
        button = QPushButton(text)
        button.setAutoDefault(False)
        button.clicked.connect(callback)
        return button

    @property
    def session_state(self):
        current = self._current_image()
        return {
            "schema_version": 1, "session_id": self._session_id,
            "fit": self._fit, "background": self._background, "allow_upscale": self._allow_upscale,
            "backdrop": self.backdrop_slider.value(), "current": current.key if current is not None else None,
            "rows": [{"id": row.key,
                      "source": {"path": str(row.source.path), "width": row.source.width,
                                 "height": row.source.height, "identity": list(row.source.identity)},
                      "box": list(row.box), "bucket": None if row.bucket is None else list(row.bucket),
                      "status": row.status} for row in self._images],
        }

    def _schedule_save(self):
        if self._save_callback is not None and self._suggestion_task is None:
            self._save_timer.start()

    def _save_progress(self, *, explicit=False):
        self.crop_width.interpretText()
        self.crop_height.interpretText()
        self._save_timer.stop()
        if self._save_callback is None:
            return True
        state = self.session_state
        try:
            if state != self._last_saved_state:
                self._save_callback(state)
                self._last_saved_state = state
        except Exception as exc:
            self.save_status.setText(f"Could not save crop progress: {exc}. Keep this window open and retry Save Progress.")
            if self._enlarged_save_status is not None:
                self._enlarged_save_status.setText(self.save_status.text())
            return False
        self.save_status.setText("Crop progress saved." if explicit else "Crop choices are saved automatically.")
        if self._enlarged_save_status is not None:
            self._enlarged_save_status.setText(self.save_status.text())
        return True

    def _autosave(self):
        if self._suggestion_task is None:
            self._save_progress()

    def _save_explicitly(self):
        self._save_progress(explicit=True)

    def _set_backdrop(self, value):
        self.source_canvas.set_backdrop(value)
        self.final_canvas.set_backdrop(value)
        self._schedule_save()

    def _set_zoom(self):
        if self._source_image is None:
            return
        value = self.zoom_choice.currentData()
        if value == 0:
            self.source_canvas.setMinimumSize(190, 180)
            self.source_canvas.setMaximumSize(16777215, 16777215)
            self.source_scroll.setWidgetResizable(True)
        else:
            self.source_scroll.setWidgetResizable(False)
            if not self._source_full_resolution:
                row = self._current_image()
                self.source_canvas.set_source(_image_pixmap(self._source_image), row.source.size)
                self._source_full_resolution = True
            if value == "actual":
                row = self._current_image()
                self.source_canvas.setFixedSize(row.source.width + 16, row.source.height + 16)
            else:
                self.source_canvas.setFixedSize(self.source_scroll.viewport().size() * value)

    def eventFilter(self, watched, event):
        if (hasattr(self, "source_scroll") and watched is self.source_scroll.viewport()
                and event.type() == QEvent.Type.Resize and hasattr(self, "zoom_choice")
                and self.zoom_choice.currentData() not in (0, "actual")):
            # Layout and scroll bars can resize the viewport again. Recompute
            # once they settle; source-pixel zoom intentionally stays fixed.
            self._zoom_timer.start(0)
        return super().eventFilter(watched, event)

    def _enlarge_crop(self):
        if self.enlarged_dialog is not None or self._source_image is None or self._suggestion_task is not None:
            return
        dialog = QDialog(self)
        dialog.setObjectName("enlargedCropEditor")
        dialog.setWindowTitle("Enlarged crop editor")
        dialog.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        layout = QVBoxLayout(dialog)
        show_final = QCheckBox("Show Final Preview")
        show_final.setToolTip("Show the final training image beside the source crop.")
        layout.addWidget(show_final)
        self._enlarged_save_status = QLabel(self.save_status.text())
        self._enlarged_save_status.setWordWrap(True)
        self._enlarged_save_status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self._enlarged_save_status)
        sizes = self._splitter.sizes()
        was_hidden = self._final_preview_widget.isHidden()
        self.enlarged_dialog = dialog
        self._preview_panel.setParent(dialog)
        layout.addWidget(self._preview_panel, 1)
        self._final_preview_widget.setVisible(False)
        show_final.toggled.connect(self._final_preview_widget.setVisible)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        self._update_actions()
        dialog.resize(self.screen().availableGeometry().size() * 0.96)
        QTimer.singleShot(0, self._set_zoom)
        try:
            dialog.exec()
        finally:
            self._preview_panel.setParent(self._splitter)
            self._splitter.addWidget(self._preview_panel)
            self._splitter.setSizes(sizes)
            self._preview_panel.show()
            self._final_preview_widget.setVisible(not was_hidden)
            self.enlarged_dialog = None
            self._enlarged_save_status = None
            dialog.deleteLater()
            self._update_actions()
            QTimer.singleShot(0, self._set_zoom)

    @property
    def approved_crops(self) -> tuple[ApprovedCrop, ...]:
        return tuple(ApprovedCrop(row.source, row.box, row.bucket)
                     for row in self._images if row.status == "Approved")

    def accept(self):
        if self._suggestion_task is None and self._save_progress() and self.import_button.isEnabled():
            self._preview_timer.stop()
            super().accept()

    def reject(self):
        if self._suggestion_task is not None:
            self._close_after_suggestion = True
            self._cancel_suggestion()
            return
        if self._save_progress():
            self._preview_timer.stop()
            super().reject()

    def closeEvent(self, event):
        if self._suggestion_task is not None:
            self.reject()
            event.ignore()
            return
        if not self._save_progress():
            event.ignore()
            return
        self._preview_timer.stop()
        super().closeEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            # Require an explicit button click or Space for an approval or import.
            event.accept()
            return
        super().keyPressEvent(event)

    def _populate(self):
        groups = {}
        with QSignalBlocker(self.image_list):
            self.image_list.clear()
            self._items = []
            for index, row in enumerate(self._images):
                size = row.source.size
                if size not in groups:
                    group = QTreeWidgetItem(self.image_list, [f"{size[0]} × {size[1]}"])
                    group.setFlags(group.flags() & ~(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable))
                    group.setFirstColumnSpanned(True)
                    group.setExpanded(True)
                    groups[size] = group
                item = QTreeWidgetItem(groups[size], [row.draft_name or row.source.path.name, row.status])
                item.setToolTip(0, str(row.source.path))
                item.setData(0, Qt.ItemDataRole.UserRole, index)
                self._items.append(item)
                if row.status == "Imported":
                    item.setHidden(True)
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            for group in groups.values():
                group.setHidden(all(group.child(index).isHidden() for index in range(group.childCount())))
        visible = [item for item in self._items if not item.isHidden()]
        if visible:
            resumed = next((item for item in visible if self._images[item.data(0, Qt.ItemDataRole.UserRole)].key == self._resume_current), visible[0])
            self.image_list.setCurrentItem(resumed)
        self._update_actions()
        self._schedule_save()

    def _show_item(self, current, previous):
        self._preview_timer.stop()
        self.suggestion_status.setText(self._suggestion_hint)
        self._current = current.data(0, Qt.ItemDataRole.UserRole) if current is not None else None
        self._source_image = None
        self._source_full_resolution = False
        self._preview_ready = False
        self.source_canvas.set_source(QPixmap())
        self.final_canvas.set_pixmap(QPixmap())
        row = self._current_image()
        if row is not None:
            self._sync_geometry(row)
            with QSignalBlocker(self.bucket_choice):
                self.bucket_choice.setCurrentIndex(0 if row.bucket is None else 1 + BUCKETS.index(row.bucket))
            self.detail.setText("Loading image…")
            self._preview_timer.start(0)
        else:
            self.detail.clear()
        self._update_actions()
        self._schedule_save()

    def _current_image(self):
        return self._images[self._current] if self._current is not None else None

    def _suggest_crop(self):
        selected = tuple(sorted(self._selected()))
        if self._suggestion_task is not None or self._caption_config is None or not selected:
            return
        errors = self._caption_config.validate()
        if errors:
            self.suggestion_status.setText("Could not suggest a crop. " + " ".join(errors))
            return
        self._preview_timer.stop()
        sources = tuple((index, self._images[index].source, self._images[index].background) for index in selected)
        config = replace(self._caption_config)
        self._suggestion_results = None
        self._suggestion_auto_approve = self.auto_approve_suggestions.isChecked()
        self._suggestion_error = ""
        self._close_after_suggestion = False

        def work(task):
            server = CaptionServer(config)
            try:
                server.start(task.cancel)
                results = []
                for position, (index, source, background) in enumerate(sources, 1):
                    if task.cancel.is_set():
                        raise CaptionCancelled("Crop suggestions cancelled.")
                    task.progress.emit(f"Suggesting crop {position:,}/{len(sources):,} · {source.path.name}")
                    try:
                        image = load_crop_preview(source, background)
                        box = server.suggest_crop(image, task.cancel)
                        if not self._valid_suggestion_box(box, source):
                            raise CaptionError("The returned crop rectangle is invalid. Review this image manually or retry.")
                    except CaptionCancelled:
                        raise
                    except Exception as exc:
                        raise CaptionError(f"{source.path.name}: {exc}") from exc
                    results.append((index, box))
                return tuple(results)
            finally:
                server.stop()

        task = Task(work, self)
        self._suggestion_task = task
        task.result.connect(self._received_suggestion)
        task.failed.connect(self._failed_suggestion)
        task.progress.connect(self._suggestion_progress)
        task.finished.connect(self._suggestion_finished)
        self.suggestion_status.setText(f"Loading the local vision model for {len(sources):,} selected images…")
        self._update_actions()
        task.start()

    @staticmethod
    def _valid_suggestion_box(box, source):
        return (
            isinstance(box, tuple) and len(box) == 4 and all(type(value) is int for value in box)
            and 0 <= box[0] < box[2] <= source.width and 0 <= box[1] < box[3] <= source.height
        )

    def _received_suggestion(self, results):
        self._suggestion_results = results

    def _suggestion_progress(self, message):
        if self._suggestion_task is not None and not self._suggestion_task.cancel.is_set():
            self.suggestion_status.setText(message)

    def _failed_suggestion(self, error):
        self._suggestion_error = error

    def _cancel_suggestion(self):
        if self._suggestion_task is not None:
            self._suggestion_task.cancel.set()
            self.cancel_suggestion_button.setEnabled(False)
            self.suggestion_status.setText("Cancelling crop suggestions and unloading the model…")

    def _suggestion_finished(self):
        task = self._suggestion_task
        self._suggestion_task = None
        if self._close_after_suggestion:
            task.deleteLater()
            self.reject()
            return
        if task.cancel.is_set():
            self.suggestion_status.setText("Crop suggestions cancelled. Previous crops and approvals were kept.")
        elif self._suggestion_error:
            self.suggestion_status.setText(
                "Could not suggest crops. " + self._suggestion_error + " Previous crops and approvals were kept."
            )
        elif self._suggestion_results is not None:
            # Validate the entire batch before changing any crop or approval.
            invalid = next((self._images[index].source for index, box in self._suggestion_results
                            if not self._valid_suggestion_box(box, self._images[index].source)), None)
            if invalid is not None:
                self.suggestion_status.setText(
                    f"Could not use the crop for {invalid.path.name}. The returned rectangle is invalid. "
                    "Previous crops and approvals were kept."
                )
            else:
                blocked = 0
                for index, box in self._suggestion_results:
                    row = self._images[index]
                    row.box, row.error = box, ""
                    upscale = crop_requires_upscaling(row.crop_size, row.fit, row.bucket)
                    approved = self._suggestion_auto_approve and (self._allow_upscale or not upscale)
                    blocked += self._suggestion_auto_approve and not approved
                    self._set_status(index, "Approved" if approved else "Pending")
                row = self._current_image()
                if row is not None:
                    self._sync_geometry(row)
                self._preview_ready = False
                self.final_canvas.set_pixmap(QPixmap())
                count = len(self._suggestion_results)
                message = f"{count:,} suggested crops ready. "
                if self._suggestion_auto_approve:
                    message += f"{count - blocked:,} approved. Review the results before importing."
                    if blocked:
                        message += f" {blocked:,} stay pending because upscaling is off. Adjust their crop or bucket, or skip them."
                else:
                    message += "Review them, then approve or adjust them."
                self.suggestion_status.setText(message)
        if not self._preview_ready:
            self._preview_timer.start(0)
        self._update_actions()
        task.deleteLater()

    def _sync_geometry(self, row):
        with QSignalBlocker(self.crop_width), QSignalBlocker(self.crop_height):
            self.crop_width.setMaximum(row.source.width)
            self.crop_height.setMaximum(row.source.height)
            self.crop_width.setValue(row.crop_size[0])
            self.crop_height.setValue(row.crop_size[1])
        self.source_canvas.set_box(row.box)

    def _resize_crop(self):
        row = self._current_image()
        if row is None:
            return
        left, top, _, _ = row.box
        width, height = self.crop_width.value(), self.crop_height.value()
        x = min(left, row.source.width - width)
        y = min(top, row.source.height - height)
        self._set_box((x, y, x + width, y + height))

    def _reset_crop(self):
        row = self._current_image()
        if row is not None:
            self._set_box((0, 0, *row.source.size))

    def _reload_source(self):
        row = self._current_image()
        if row is None or self._suggestion_task is not None:
            return
        try:
            source = _inspect_crop_source(row.source.path.resolve(strict=True))
        except (OSError, ValueError) as exc:
            self.detail.setText(f"Could not reload {row.source.path.name}: {exc}")
            return
        row.source, row.box, row.bucket, row.error = source, (0, 0, *source.size), None, ""
        self._set_status(self._current, "Pending")
        self._source_image = None
        self._source_full_resolution = False
        self._preview_ready = False
        self.source_canvas.set_source(QPixmap())
        self.final_canvas.set_pixmap(QPixmap())
        self._sync_geometry(row)
        with QSignalBlocker(self.bucket_choice):
            self.bucket_choice.setCurrentIndex(0)
        self._resume_current = row.key
        self._populate()

    def _set_box(self, box):
        row = self._current_image()
        if row is not None and row.box != box:
            row.box = box
            self._sync_geometry(row)
            self._edit_current()
            self._schedule_save()

    def _set_bucket(self):
        row = self._current_image()
        if row is not None:
            row.bucket = self.bucket_choice.currentData()
            self._edit_current()
            self._schedule_save()

    def _edit_current(self):
        if self._current_image().status != "Pending" or not self._preview_timer.isActive():
            self._set_status(self._current, "Pending")
            self._preview_ready = False
            self.final_canvas.set_pixmap(QPixmap())
            self.detail.setText("Updating final preview…")
            self._update_actions()
        self._preview_timer.start(65)

    def _refresh_preview(self):
        row = self._current_image()
        if row is None:
            return
        try:
            if self._source_image is None:
                self._source_image = load_crop_preview(row.source, row.background)
                source_display = self._source_image
                if max(row.source.size) > 2048:
                    scale = 2048 / max(row.source.size)
                    display_size = tuple(max(1, round(size * scale)) for size in row.source.size)
                    source_display = source_display.resize(display_size, Image.Resampling.LANCZOS)
                self.source_canvas.set_source(_image_pixmap(source_display), row.source.size)
                self._set_zoom()
            automatic = nearest_bucket(*row.crop_size)
            self.bucket_choice.setItemText(0, f"Auto · {automatic[0]} × {automatic[1]}")
            rendered = crop_training_preview(
                self._source_image, row.box, row.fit, row.background, bucket=row.bucket,
            )
            self.final_canvas.set_pixmap(_image_pixmap(rendered))
            row.error = ""
            upscale = crop_requires_upscaling(row.crop_size, row.fit, row.bucket)
            self._preview_ready = self._allow_upscale or not upscale
            fit = "Crop to fill" if row.fit == "crop" else "Pad to fit"
            note = f"{row.crop_size[0]} × {row.crop_size[1]} crop → {rendered.width} × {rendered.height} · {fit}"
            if upscale:
                note += "\nRequires upscaling." if self._allow_upscale else "\nUpscaling is off. Adjust the crop or bucket, or skip this image."
            self.detail.setText(note)
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            row.error = str(exc)
            self._preview_ready = False
            self.final_canvas.set_pixmap(QPixmap())
            if row.status == "Approved":
                self._set_status(self._current, "Pending")
            self.detail.setText(f"{row.source.path.name} · {exc}")
        self._update_actions()

    def _selected(self):
        return [item.data(0, Qt.ItemDataRole.UserRole) for item in self.image_list.selectedItems()]

    def _batch_selection_valid(self, row, selected):
        return bool(selected) and all(
            self._images[index].source.size == row.source.size and not self._images[index].error
            and (self._allow_upscale or not crop_requires_upscaling(row.crop_size, self._images[index].fit, row.bucket))
            for index in selected
        )

    def _update_actions(self):
        row = self._current_image()
        selected = self._selected()
        idle = self._suggestion_task is None
        self.image_list.setEnabled(idle)
        self.source_canvas.setEnabled(idle)
        ready = idle and row is not None and self._preview_ready
        batch = ready and self._batch_selection_valid(row, selected)
        self.approve_button.setEnabled(ready)
        self.approve_selected_button.setEnabled(batch)
        self.skip_button.setEnabled(idle and row is not None and row.status != "Skipped")
        self.skip_selected_button.setEnabled(idle and any(self._images[index].status != "Skipped" for index in selected))
        self.match_button.setEnabled(idle and row is not None and any(
            candidate.status == "Pending" and candidate.source.size == row.source.size for candidate in self._images
        ))
        for control in (self.crop_width, self.crop_height, self.reset_button, self.bucket_choice):
            control.setEnabled(idle and self._source_image is not None)
        self.enlarge_button.setEnabled(idle and self._source_image is not None and self.enlarged_dialog is None)
        self.reload_source_button.setEnabled(idle and row is not None)
        self.backdrop_slider.setEnabled(idle)
        self.zoom_choice.setEnabled(idle and self._source_image is not None)
        self.reset_backdrop_button.setEnabled(idle)
        self.save_button.setEnabled(idle)
        self.suggest_button.setEnabled(idle and self._caption_config is not None and bool(selected))
        self.suggest_button.setToolTip(
            f"Suggest a separate crop for each of the {len(selected):,} selected source images. "
            "Ctrl-click or Shift-click a subset, or press Ctrl+A in the image list to select all."
        )
        self.auto_approve_suggestions.setEnabled(idle and self._caption_config is not None)
        self.cancel_suggestion_button.setEnabled(not idle and not self._suggestion_task.cancel.is_set())
        counts = {status: 0 for status in ("Pending", "Approved", "Skipped", "Imported")}
        for candidate in self._images:
            counts[candidate.status] += 1
        self.summary.setText("   ·   ".join(f"{count:,} {status.lower()}" for status, count in counts.items()))
        self.import_button.setEnabled(idle and bool(counts["Approved"]))

    def _set_status(self, index, status):
        self._images[index].status = status
        self._items[index].setText(1, status)
        self._schedule_save()

    def _select_matching(self):
        row = self._current_image()
        with QSignalBlocker(self.image_list):
            self.image_list.clearSelection()
            for index, candidate in enumerate(self._images):
                if candidate.status == "Pending" and candidate.source.size == row.source.size:
                    self._items[index].setSelected(True)
        self._update_actions()

    def _approve_image(self):
        self._set_status(self._current, "Approved")
        self._advance()

    def _approve_selected(self):
        row = self._current_image()
        for index in self._selected():
            candidate = self._images[index]
            candidate.box, candidate.bucket = row.box, row.bucket
            self._set_status(index, "Approved")
        self._advance()

    def _skip_image(self):
        self._set_status(self._current, "Skipped")
        self._advance()

    def _skip_selected(self):
        for index in self._selected():
            self._set_status(index, "Skipped")
        self._advance()

    def _advance(self):
        start = (self._current + 1) if self._current is not None else 0
        next_index = next((index for index in chain(range(start, len(self._images)), range(start))
                           if self._images[index].status == "Pending"), None)
        if next_index is not None:
            self.image_list.setCurrentItem(self._items[next_index])
            self.image_list.scrollToItem(self._items[next_index])
        self._update_actions()
