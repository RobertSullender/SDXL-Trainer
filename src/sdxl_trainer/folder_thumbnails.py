"""Read-only previews for the themed folder chooser."""
from __future__ import annotations

import os
from pathlib import Path
from threading import Event

from PySide6.QtCore import QAbstractListModel, QModelIndex, QObject, QRunnable, QSize, QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QFileSystemModel, QLabel, QListView, QSizePolicy, QStyle, QVBoxLayout, QWidget,
)

from .browser_thumbnails import ICON_SIZE, thumbnail_pool
from .dataset import SUPPORTED_EXTENSIONS


_GRID_SIZE = QSize(116, 120)


class _ScanResult(QObject):
    ready = Signal(object, object, str)


class _ScanFolder(QRunnable):
    def __init__(self, directory, cancel):
        super().__init__()
        self.directory = directory
        self.cancel = cancel
        self.result = _ScanResult()

    def run(self):
        files = []
        error = ""
        try:
            with os.scandir(self.directory) as entries:
                for entry in entries:
                    if self.cancel.is_set():
                        return
                    if Path(entry.name).suffix.lower() not in SUPPORTED_EXTENSIONS or not entry.is_file():
                        continue
                    files.append(entry.path)
        except OSError:
            error = "Could not read this folder."
        if not self.cancel.is_set():
            self.result.ready.emit(self.cancel, sorted(files, key=os.path.basename), error)


class _FolderImageModel(QAbstractListModel):
    def __init__(self, provider, placeholder, parent):
        super().__init__(parent)
        self._provider = provider
        self._placeholder = placeholder
        self._paths = []
        self._rows = {}
        provider.thumbnails_ready.connect(self._thumbnail_ready)

    def set_paths(self, paths):
        self.beginResetModel()
        self._paths = paths
        self._rows = {path: row for row, path in enumerate(paths)}
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._paths)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        path = self._paths[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return os.path.basename(path)
        if role == Qt.ItemDataRole.DecorationRole:
            icon = self._provider.icon_for_path(path)
            return self._placeholder if icon.isNull() else icon
        if role == Qt.ItemDataRole.SizeHintRole:
            # Keep the same cell geometry when placeholders become thumbnails.
            return _GRID_SIZE - QSize(4, 4)
        if role in (Qt.ItemDataRole.UserRole, Qt.ItemDataRole.ToolTipRole):
            return path
        return None

    def _thumbnail_ready(self, path):
        row = self._rows.get(path)
        if row is not None:
            index = self.index(row)
            self.dataChanged.emit(index, index, [Qt.ItemDataRole.DecorationRole])


class FolderThumbnails(QWidget):
    def __init__(self, dialog, provider):
        super().__init__(dialog)
        self._provider = provider
        self._directory = ""
        self._cancel = Event()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Folder thumbnails"))
        self._folder_name = QLabel()
        self._folder_name.setTextFormat(Qt.TextFormat.PlainText)
        self._folder_name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        layout.addWidget(self._folder_name)

        self.grid = QListView()
        self.grid.setObjectName("folderThumbnailGrid")
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setMovement(QListView.Movement.Static)
        self.grid.setStyleSheet("QListView#folderThumbnailGrid::item { padding: 0; }")
        self.grid.setIconSize(ICON_SIZE)
        self.grid.setGridSize(_GRID_SIZE)
        self.grid.setUniformItemSizes(True)
        self.grid.setLayoutMode(QListView.LayoutMode.Batched)
        self.grid.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.grid.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.grid.setMinimumWidth(248)
        self.grid.verticalScrollBar().valueChanged.connect(provider.clear_pending)
        placeholder = self.style().standardIcon(QStyle.StandardPixmap.SP_FileIcon)
        self._model = _FolderImageModel(provider, placeholder, self.grid)
        self.grid.setModel(self._model)
        layout.addWidget(self.grid, 1)

        self._status = QLabel("Loading thumbnails…")
        self._status.setObjectName("muted")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(70)
        self._timer.timeout.connect(self._scan)
        dialog.currentChanged.connect(self._highlighted)
        dialog.directoryEntered.connect(self._request)
        model = dialog.findChild(QFileSystemModel)
        if model is not None:
            model.rootPathChanged.connect(self._request)
        dialog.finished.connect(self._stop_scan)
        self._request(dialog.directory().absolutePath())

    def _highlighted(self, path):
        if path and os.path.isdir(path):
            self._request(path)
        else:
            self._request(self.window().directory().absolutePath())

    def _stop_scan(self):
        self._cancel.set()
        self._timer.stop()

    def _request(self, path):
        if not path or path == self._directory:
            return
        self._stop_scan()
        self._provider.clear_pending()
        self._directory = path
        self._cancel = Event()
        self._model.set_paths([])
        self._folder_name.setText(Path(path).name or path)
        self._folder_name.setToolTip(path)
        self._status.setText("Loading thumbnails…")
        self._timer.start()

    def _scan(self):
        scan = _ScanFolder(self._directory, self._cancel)
        scan.result.ready.connect(self._show_files, Qt.ConnectionType.QueuedConnection)
        thumbnail_pool().start(scan)

    def _show_files(self, cancel, files, error):
        if cancel is not self._cancel or cancel.is_set():
            return
        self._model.set_paths(files)
        self._status.setText(error or (f"{len(files):,} images" if files else "No images in this folder."))
