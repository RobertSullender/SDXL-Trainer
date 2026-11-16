"""Exercise the real widget-based dialogs without a desktop or native file picker."""
import os
from pathlib import Path
from time import monotonic, sleep

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QTimer, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QDialog, QFileDialog, QFileIconProvider, QLineEdit, QListView,
    QMainWindow,
)

from sdxl_trainer import file_dialogs
from sdxl_trainer.browser_thumbnails import ThumbnailIconProvider, thumbnail_pool


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    yield application
    assert thumbnail_pool().waitForDone(5_000)
    application.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    application.processEvents()


def _dispose(dialog):
    dialog.close()
    dialog.deleteLater()
    QApplication.sendPostedEvents(dialog, QEvent.Type.DeferredDelete)


def _wait_for(app, predicate):
    until = monotonic() + 5
    while monotonic() < until:
        app.processEvents()
        if predicate():
            return
        sleep(0.01)
    assert predicate()


def _image_fixture(path, color, *, size=(144, 96)):
    image = QImage(*size, QImage.Format.Format_RGB32)
    image.fill(QColor(color))
    assert image.save(str(path))


def _thumbnail_color(icon):
    if not isinstance(icon, QIcon) or icon.isNull():
        return None
    image = icon.pixmap(80, 80).toImage()
    return image.pixelColor(image.width() // 2, image.height() // 2).name()


def _item_with_name(view, name):
    model, root = view.model(), view.rootIndex()
    for row in range(model.rowCount(root)):
        index = model.index(row, 0, root)
        if index.data() == name:
            return index


def test_dialog_window_controls_and_state_transitions(app, tmp_path):
    parent = QMainWindow()
    dialog = file_dialogs._dialog(parent, "Open project", str(tmp_path), QFileDialog.FileMode.Directory)
    try:
        assert dialog.testOption(QFileDialog.Option.DontUseNativeDialog)
        assert dialog.testOption(QFileDialog.Option.ShowDirsOnly)
        assert dialog.parentWidget() is None
        assert dialog.windowType() == Qt.WindowType.Window
        assert dialog.windowFlags() & Qt.WindowType.CustomizeWindowHint
        assert dialog.windowFlags() & Qt.WindowType.WindowMinimizeButtonHint
        assert dialog.windowFlags() & Qt.WindowType.WindowMaximizeButtonHint
        dialog.show()
        app.processEvents()
        dialog.showMinimized()
        app.processEvents()
        assert dialog.isMinimized()
        dialog.showNormal()
        app.processEvents()
        assert not dialog.isMinimized() and not dialog.isMaximized()
        dialog.showMaximized()
        app.processEvents()
        assert dialog.isMaximized()
        dialog.showNormal()
        app.processEvents()
        assert not dialog.isMaximized()
    finally:
        _dispose(dialog)
        parent.close()


def test_real_directory_selection_and_cancel(app, tmp_path):
    root = tmp_path / "projects"
    root.mkdir()
    def accept():
        dialog = app.activeModalWidget()
        assert isinstance(dialog, QFileDialog)
        dialog.accept()
    QTimer.singleShot(0, accept)
    assert file_dialogs.get_existing_directory(None, "Open", str(root)) == str(root)
    QTimer.singleShot(0, lambda: app.activeModalWidget().reject())
    assert file_dialogs.get_existing_directory(None, "Open", str(root)) == ""


def test_parentless_browser_still_uses_application_modality(app, tmp_path):
    parent = QMainWindow()
    parent.show()
    observed = []
    def inspect():
        dialog = app.activeModalWidget()
        observed.append((dialog is not None, dialog.parentWidget() is None, dialog.isModal(),
                         dialog.windowModality() == Qt.WindowModality.ApplicationModal))
        dialog.reject()
    QTimer.singleShot(0, inspect)
    try:
        assert file_dialogs.get_existing_directory(parent, "Open", str(tmp_path)) == ""
        assert observed == [(True, True, True, True)]
    finally:
        parent.close()


def test_real_file_and_save_selection(app, tmp_path):
    file = tmp_path / "image.png"
    file.write_bytes(b"image")
    def select():
        dialog = app.activeModalWidget()
        dialog.selectFile(str(file))
        dialog.accept()
    QTimer.singleShot(0, select)
    selected, chosen_filter = file_dialogs.get_open_file_name(None, "Open", str(tmp_path), "Images (*.png)")
    assert selected == str(file)
    assert chosen_filter == "Images (*.png)"
    target = tmp_path / "model.safetensors"
    def save():
        dialog = app.activeModalWidget()
        assert dialog.acceptMode() == QFileDialog.AcceptMode.AcceptSave
        dialog.selectFile(str(target))
        dialog.accept()
    QTimer.singleShot(0, save)
    selected, chosen_filter = file_dialogs.get_save_file_name(None, "Save", str(target), "Safetensors (*.safetensors)")
    assert selected == str(target)
    assert chosen_filter == "Safetensors (*.safetensors)"


def test_open_file_browser_shows_image_thumbnails(app, tmp_path):
    path = tmp_path / "red.png"
    _image_fixture(path, "#be3152")
    dialog = file_dialogs._dialog(None, "Import images", str(tmp_path),
                                  QFileDialog.FileMode.ExistingFiles, "Images (*.png)")
    try:
        dialog.show()
        view = dialog.findChild(QListView, "listView")
        assert dialog.viewMode() == QFileDialog.ViewMode.List
        assert view.isVisible() and view.iconSize().width() >= 64

        def image_index():
            model = view.model()
            root = view.rootIndex()
            for row in range(model.rowCount(root)):
                index = model.index(row, 0, root)
                if index.data() == path.name:
                    return index

        def has_thumbnail():
            index = image_index()
            return index is not None and _thumbnail_color(index.data(Qt.ItemDataRole.DecorationRole)) == "#be3152"

        _wait_for(app, has_thumbnail)
        view.setCurrentIndex(image_index())
        dialog.accept()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert dialog.selectedFiles() == [str(path)]
    finally:
        _dispose(dialog)


def test_file_browser_renders_full_thumbnail_after_navigating_from_selection(app, tmp_path):
    first = tmp_path / "square.png"
    _image_fixture(first, "#7aab4f", size=(160, 160))
    subfolder = tmp_path / "portraits"
    subfolder.mkdir()
    portrait = subfolder / "portrait.png"
    color = "#d45545"
    _image_fixture(portrait, color, size=(96, 192))

    # Some desktop icon themes provide a small raster icon until the real
    # thumbnail arrives. An icon grid must reserve the full thumbnail height.
    small_pixmap = QPixmap(24, 24)
    small_pixmap.fill(QColor("#09c399"))
    small_icon = QIcon(small_pixmap)

    class SmallIconProvider(QFileIconProvider):
        def icon(self, _):
            return small_icon

    dialog = file_dialogs._dialog(None, "Import images", str(tmp_path),
                                  QFileDialog.FileMode.ExistingFiles, "Images (*.png)")
    provider = SmallIconProvider()
    dialog.setIconProvider(provider)
    try:
        dialog.show()
        view = dialog.findChild(QListView, "listView")
        name = dialog.findChild(QLineEdit, "fileNameEdit")
        _wait_for(app, lambda: _item_with_name(view, subfolder.name) is not None
                  and _item_with_name(view, first.name) is not None)
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton,
                         pos=view.visualRect(_item_with_name(view, first.name)).center())
        assert name.text() == first.name
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton,
                         pos=view.visualRect(_item_with_name(view, subfolder.name)).center())
        QTest.keyClick(view, Qt.Key.Key_Return)
        _wait_for(app, lambda: dialog.directory().absolutePath() == str(subfolder))

        def has_thumbnail():
            index = _item_with_name(view, portrait.name)
            return (index is not None
                    and _thumbnail_color(index.data(Qt.ItemDataRole.DecorationRole)) == color)

        _wait_for(app, has_thumbnail)
        index = _item_with_name(view, portrait.name)
        bounds = view.visualRect(index)
        image = view.viewport().grab().toImage()
        scale = image.devicePixelRatio()
        left, right = round(bounds.left() * scale), round(bounds.right() * scale)
        top, bottom = round(bounds.top() * scale), round(bounds.bottom() * scale)
        center = (left + right) // 2
        painted = [y for y in range(top, bottom) if image.pixelColor(center, y).name() == color]
        assert len(painted) >= round((view.iconSize().height() - 2) * scale)
        assert any(image.pixelColor(x, y) != image.pixelColor(left + 1, y)
                   for y in range(painted[-1] + 3, bottom - 1)
                   for x in range(left + 3, right - 2)), "The filename must be painted below the image"
        assert name.text() == ""

        name.setText(portrait.name)
        dialog.setDirectory(str(tmp_path))
        _wait_for(app, lambda: name.text() == "")
    finally:
        _dispose(dialog)


def test_folder_browser_previews_current_and_highlighted_folders(app, tmp_path):
    root_image = tmp_path / "root.png"
    _image_fixture(root_image, "#be3152")
    folder = tmp_path / "photos"
    folder.mkdir()
    folder_image = folder / "child.png"
    _image_fixture(folder_image, "#3152be")
    originals = {file: file.read_bytes() for file in (root_image, folder_image)}

    dialog = file_dialogs._dialog(None, "Import folder", str(tmp_path), QFileDialog.FileMode.Directory)
    try:
        dialog.show()
        grid = dialog.findChild(QListView, "folderThumbnailGrid")
        assert grid is not None and grid.isVisible()
        assert dialog.testOption(QFileDialog.Option.ShowDirsOnly)

        def has_preview(path, color):
            model = grid.model()
            if model.rowCount() != 1:
                return False
            index = model.index(0, 0)
            return (index.data(Qt.ItemDataRole.UserRole) == str(path)
                    and _thumbnail_color(index.data(Qt.ItemDataRole.DecorationRole)) == color)

        _wait_for(app, lambda: has_preview(root_image, "#be3152"))
        assert dialog.selectedFiles() == [str(tmp_path)]
        view_name = "treeView" if dialog.viewMode() == QFileDialog.ViewMode.Detail else "listView"
        view = dialog.findChild(QAbstractItemView, view_name)
        model, root = view.model(), view.rootIndex()
        _wait_for(app, lambda: model.rowCount(root) == 1)
        index = model.index(0, 0, root)
        assert index.data() == folder.name
        view.setCurrentIndex(index)
        _wait_for(app, lambda: has_preview(folder_image, "#3152be"))
        assert dialog.directory().absolutePath() == str(tmp_path)
        QTest.mouseClick(grid.viewport(), Qt.MouseButton.LeftButton,
                         pos=grid.visualRect(grid.model().index(0, 0)).center())
        assert dialog.selectedFiles() == [str(folder)]
        dialog.accept()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert dialog.selectedFiles() == [str(folder)]
        assert {file: file.read_bytes() for file in originals} == originals
    finally:
        _dispose(dialog)


def test_folder_browser_loads_previews_past_first_screen_on_scroll(app, tmp_path):
    color = "#3152be"
    paths = [tmp_path / f"image-{number:03d}.png" for number in range(96)]
    _image_fixture(paths[0], color)
    for path in paths[1:]:
        path.hardlink_to(paths[0])

    dialog = file_dialogs._dialog(None, "Import folder", str(tmp_path), QFileDialog.FileMode.Directory)
    try:
        dialog.show()
        grid = dialog.findChild(QListView, "folderThumbnailGrid")
        provider = dialog.findChild(ThumbnailIconProvider)
        _wait_for(app, lambda: grid.model().rowCount() == len(paths))
        model = grid.model()
        first, last = model.index(0, 0), model.index(len(paths) - 1, 0)
        _wait_for(app, lambda: provider.has_thumbnail(first.data(Qt.ItemDataRole.UserRole)))
        last_path = last.data(Qt.ItemDataRole.UserRole)
        assert last_path == str(paths[-1])
        assert not provider.has_thumbnail(last_path)
        grid.scrollTo(last, QAbstractItemView.ScrollHint.PositionAtBottom)
        _wait_for(app, lambda: provider.has_thumbnail(last_path))
        assert grid.viewport().rect().intersects(grid.visualRect(last))
        assert _thumbnail_color(last.data(Qt.ItemDataRole.DecorationRole)) == color
        assert dialog.selectedFiles() == [str(tmp_path)]
    finally:
        _dispose(dialog)
