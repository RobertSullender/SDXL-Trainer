"""Review source crops and their SDXL bucket previews before importing."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain

from PIL import Image
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView, QLabel,
    QPushButton, QSpinBox, QSplitter, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from .dataset import (
    BUCKETS, ApprovedCrop, CropSource, crop_requires_upscaling, crop_training_preview,
    load_crop_preview, nearest_bucket,
)


def _image_pixmap(image):
    return QPixmap.fromImage(QImage(
        image.tobytes(), image.width, image.height, image.width * 3, QImage.Format.Format_RGB888,
    ).copy())


class _ImageCanvas(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(190, 180)
        self.pixmap = QPixmap()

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
        painter.fillRect(self.rect(), QColor("#090a10"))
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
    bucket: tuple[int, int] | None = None
    status: str = "Pending"
    error: str = ""

    @property
    def crop_size(self):
        left, top, right, bottom = self.box
        return right - left, bottom - top


class CropReviewDialog(QDialog):
    def __init__(self, sources: Iterable[CropSource], fit: str, background: str, *, allow_upscale: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Review crops before import")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self._fit = fit
        self._background = background
        self._allow_upscale = allow_upscale
        self._images = [_ReviewImage(source, (0, 0, *source.size)) for source in sources]
        self._items = []
        self._current: int | None = None
        self._source_image = None
        self._preview_ready = False

        layout = QVBoxLayout(self)
        splitter = QSplitter()
        layout.addWidget(splitter, 1)
        left = QWidget()
        list_layout = QVBoxLayout(left)
        list_layout.setContentsMargins(0, 0, 0, 0)
        self.image_list = QTreeWidget()
        self.image_list.setObjectName("cropReviewImages")
        self.image_list.setHeaderLabels(["Source images", "Review"])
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
        self.match_button = self._button("Select matching size", self._select_matching)
        self.match_button.setToolTip("Select pending images with the same source width and height as the current image.")
        self.skip_selected_button = self._button("Skip selected", self._skip_selected)
        list_layout.addWidget(self.match_button)
        list_layout.addWidget(self.skip_selected_button)
        splitter.addWidget(left)

        panel = QWidget()
        controls = QVBoxLayout(panel)
        controls.setContentsMargins(8, 0, 0, 0)
        previews = QHBoxLayout()
        self.source_canvas = _CropCanvas()
        self.final_canvas = _ImageCanvas()
        self.final_canvas.setAccessibleName("Final training preview")
        for title, canvas in (("Source image and crop", self.source_canvas), ("Final training preview", self.final_canvas)):
            column = QVBoxLayout()
            column.addWidget(QLabel(title))
            column.addWidget(canvas, 1)
            previews.addLayout(column, 1)
        controls.addLayout(previews, 1)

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
        self.reset_button = self._button("Reset crop", self._reset_crop)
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
        bucket_row.addStretch()
        controls.addLayout(bucket_row)
        self.detail = QLabel()
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setWordWrap(True)
        self.detail.setMinimumHeight(self.detail.fontMetrics().lineSpacing() * 2)
        controls.addWidget(self.detail)

        actions = QHBoxLayout()
        self.approve_button = self._button("Approve image", self._approve_image)
        self.approve_selected_button = self._button("Apply crop and approve selected", self._approve_selected)
        self.approve_selected_button.setToolTip("Select images of the same size, then adjust the displayed crop before applying it.")
        self.skip_button = self._button("Skip image", self._skip_image)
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
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.import_button = buttons.addButton("Import approved images", QDialogButtonBox.ButtonRole.AcceptRole)
        self.import_button.setObjectName("primary")
        self.import_button.setAutoDefault(False)
        self.import_button.setDefault(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        footer.addWidget(buttons)
        layout.addLayout(footer)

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
    def approved_crops(self) -> tuple[ApprovedCrop, ...]:
        return tuple(ApprovedCrop(row.source, row.box, row.bucket)
                     for row in self._images if row.status == "Approved")

    def accept(self):
        if self.import_button.isEnabled():
            super().accept()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            # Require an explicit button click or Space for an approval or import.
            event.accept()
            return
        super().keyPressEvent(event)

    def _populate(self):
        groups = {}
        with QSignalBlocker(self.image_list):
            for index, row in enumerate(self._images):
                size = row.source.size
                if size not in groups:
                    group = QTreeWidgetItem(self.image_list, [f"{size[0]} × {size[1]}"])
                    group.setFlags(group.flags() & ~(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable))
                    group.setFirstColumnSpanned(True)
                    group.setExpanded(True)
                    groups[size] = group
                item = QTreeWidgetItem(groups[size], [row.source.path.name, row.status])
                item.setToolTip(0, str(row.source.path))
                item.setData(0, Qt.ItemDataRole.UserRole, index)
                self._items.append(item)
        if self._items:
            self.image_list.setCurrentItem(self._items[0])
        self._update_actions()

    def _show_item(self, current, previous):
        self._preview_timer.stop()
        self._current = current.data(0, Qt.ItemDataRole.UserRole) if current is not None else None
        self._source_image = None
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

    def _current_image(self):
        return self._images[self._current] if self._current is not None else None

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

    def _set_box(self, box):
        row = self._current_image()
        if row is not None and row.box != box:
            row.box = box
            self._sync_geometry(row)
            self._edit_current()

    def _set_bucket(self):
        row = self._current_image()
        if row is not None:
            row.bucket = self.bucket_choice.currentData()
            self._edit_current()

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
                self._source_image = load_crop_preview(row.source, self._background)
                source_display = self._source_image
                if max(row.source.size) > 2048:
                    scale = 2048 / max(row.source.size)
                    display_size = tuple(max(1, round(size * scale)) for size in row.source.size)
                    source_display = source_display.resize(display_size, Image.Resampling.LANCZOS)
                self.source_canvas.set_source(_image_pixmap(source_display), row.source.size)
            automatic = nearest_bucket(*row.crop_size)
            self.bucket_choice.setItemText(0, f"Auto · {automatic[0]} × {automatic[1]}")
            rendered = crop_training_preview(
                self._source_image, row.box, self._fit, self._background, bucket=row.bucket,
            )
            self.final_canvas.set_pixmap(_image_pixmap(rendered))
            row.error = ""
            upscale = crop_requires_upscaling(row.crop_size, self._fit, row.bucket)
            self._preview_ready = self._allow_upscale or not upscale
            fit = "Crop to fill" if self._fit == "crop" else "Pad to fit"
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
            for index in selected
        )

    def _update_actions(self):
        row = self._current_image()
        selected = self._selected()
        ready = row is not None and self._preview_ready
        batch = ready and self._batch_selection_valid(row, selected)
        self.approve_button.setEnabled(ready)
        self.approve_selected_button.setEnabled(batch)
        self.skip_button.setEnabled(row is not None and row.status != "Skipped")
        self.skip_selected_button.setEnabled(any(self._images[index].status != "Skipped" for index in selected))
        self.match_button.setEnabled(row is not None and any(
            candidate.status == "Pending" and candidate.source.size == row.source.size for candidate in self._images
        ))
        for control in (self.crop_width, self.crop_height, self.reset_button, self.bucket_choice):
            control.setEnabled(self._source_image is not None)
        counts = {status: 0 for status in ("Pending", "Approved", "Skipped")}
        for candidate in self._images:
            counts[candidate.status] += 1
        self.summary.setText("   ·   ".join(f"{count:,} {status.lower()}" for status, count in counts.items()))
        self.import_button.setEnabled(not counts["Pending"] and bool(counts["Approved"]))

    def _set_status(self, index, status):
        self._images[index].status = status
        self._items[index].setText(1, status)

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
