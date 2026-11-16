"""Load local file-browser thumbnails without blocking the Qt views."""
from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
import stat

from PIL import Image, ImageOps
from PySide6.QtCore import QCoreApplication, QIdentityProxyModel, QObject, QRunnable, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap

from .dataset import SUPPORTED_EXTENSIONS


ICON_SIZE = QSize(96, 96)


def thumbnail_pool():
    app = QCoreApplication.instance()
    pool = app.findChild(QThreadPool, "fileBrowserThumbnailPool")
    if pool is None:
        pool = QThreadPool(app)
        pool.setObjectName("fileBrowserThumbnailPool")
        pool.setMaxThreadCount(4)
        app.aboutToQuit.connect(pool.waitForDone)
    return pool


class _ThumbnailResult(QObject):
    ready = Signal(str, QImage)


class _ReadThumbnail(QRunnable):
    def __init__(self, path, result):
        super().__init__()
        self.path = path
        self.result = result

    def run(self):
        try:
            with os.fdopen(os.open(self.path, os.O_RDONLY | os.O_NONBLOCK), "rb") as stream:
                image = self._decode(stream) if stat.S_ISREG(os.fstat(stream.fileno()).st_mode) else QImage()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            image = QImage()
        self.result.ready.emit(self.path, image)

    @staticmethod
    def _decode(stream):
        with Image.open(stream) as source:
            source.draft("RGB", (192, 192))
            oriented = ImageOps.exif_transpose(source)
            oriented.thumbnail((192, 192), Image.Resampling.LANCZOS)
            pixels = oriented.convert("RGBA")
            return QImage(pixels.tobytes(), pixels.width, pixels.height,
                          pixels.width * 4, QImage.Format.Format_RGBA8888).copy()


class ThumbnailIconProvider(QObject):
    thumbnails_ready = Signal(str)

    def __init__(self, dialog):
        super().__init__(dialog)
        self._cache = OrderedDict()
        self._pending = OrderedDict()
        self._running = set()
        self._closed = False
        dialog.finished.connect(self.stop)

    def icon_for_path(self, path: str) -> QIcon:
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        if not self._closed and path not in self._running and path not in self._pending:
            if len(self._pending) >= 128:
                self._pending.popitem(last=True)
            self._pending[path] = None
            self._start_pending()
        return QIcon()

    def has_thumbnail(self, path: str) -> bool:
        return path in self._cache and not self._cache[path].isNull()

    def clear_pending(self, *_):
        self._pending.clear()

    def stop(self, *_):
        self._closed = True
        self.clear_pending()

    def _start_pending(self):
        while self._pending and len(self._running) < 2:
            path, _ = self._pending.popitem(last=False)
            result = _ThumbnailResult()
            result.ready.connect(self._complete, Qt.ConnectionType.QueuedConnection)
            self._running.add(path)
            thumbnail_pool().start(_ReadThumbnail(path, result))

    def _complete(self, path, image):
        self._running.discard(path)
        if self._closed:
            return
        self._cache[path] = QIcon(QPixmap.fromImage(image)) if not image.isNull() else QIcon()
        if len(self._cache) > 256:
            self._cache.popitem(last=False)
        self.thumbnails_ready.emit(path)
        self._start_pending()


class ImageThumbnailModel(QIdentityProxyModel):
    def __init__(self, provider, parent):
        super().__init__(parent)
        self._provider = provider
        provider.thumbnails_ready.connect(self._thumbnail_ready)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DecorationRole and index.isValid() and index.column() == 0:
            source_index = self.mapToSource(index)
            model = self.sourceModel()
            path = model.filePath(source_index)
            if Path(path).suffix.lower() in SUPPORTED_EXTENSIONS and not model.isDir(source_index):
                icon = self._provider.icon_for_path(path)
                if not icon.isNull():
                    return icon
        return super().data(index, role)

    def _thumbnail_ready(self, path):
        index = self.mapFromSource(self.sourceModel().index(path))
        if index.isValid():
            self.dataChanged.emit(index, index, [Qt.ItemDataRole.DecorationRole])
