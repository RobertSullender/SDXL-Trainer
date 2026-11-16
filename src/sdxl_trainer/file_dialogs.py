"""Application-themed file dialogs with normal desktop window controls."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QDialog, QFileDialog, QLineEdit, QListView, QSplitter, QStyledItemDelegate

from .browser_thumbnails import ICON_SIZE, ImageThumbnailModel, ThumbnailIconProvider
from .folder_thumbnails import FolderThumbnails
from .theme import FILE_DIALOG_OPTIONS


WINDOW_FLAGS = (Qt.WindowType.Window | Qt.WindowType.CustomizeWindowHint |
                Qt.WindowType.WindowTitleHint | Qt.WindowType.WindowSystemMenuHint |
                Qt.WindowType.WindowMinMaxButtonsHint | Qt.WindowType.WindowCloseButtonHint)


class _ThumbnailTileDelegate(QStyledItemDelegate):
    def sizeHint(self, option, index):
        # The first item can still have a small generic icon while thumbnails
        # load. Keep Qt's uniform item size independent of that icon.
        return QSize(140, ICON_SIZE.height() + option.fontMetrics.height() + 14)


def _dialog(parent, title, directory, file_mode, name_filter="", options=FILE_DIALOG_OPTIONS,
            *, save=False):
    # A parented modal window is attached to its parent by GNOME/Mutter, which
    # prevents independent minimization on Wayland. The dialog is application
    # modal via exec() but has its own top-level desktop window.
    dialog = QFileDialog(None, WINDOW_FLAGS)
    if parent is not None:
        dialog.setWindowIcon(parent.window().windowIcon())
    # Must be set before other properties or showing the dialog.
    dialog.setOptions(options | FILE_DIALOG_OPTIONS)
    dialog.setWindowTitle(title)
    dialog.setFileMode(file_mode)
    if file_mode == QFileDialog.FileMode.Directory:
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
    if save:
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
    if name_filter:
        dialog.setNameFilter(name_filter)
    if directory:
        path = Path(directory).expanduser()
        if path.is_dir():
            dialog.setDirectory(str(path))
        else:
            if str(path.parent) != ".":
                dialog.setDirectory(str(path.parent))
            dialog.selectFile(path.name)
    if file_mode == QFileDialog.FileMode.Directory:
        splitter = dialog.findChild(QSplitter, "splitter")
        if splitter is not None:
            provider = ThumbnailIconProvider(dialog)
            panel = FolderThumbnails(dialog, provider)
            splitter.addWidget(panel)
            splitter.setStretchFactor(splitter.indexOf(panel), 0)
            splitter.setCollapsible(splitter.indexOf(panel), False)
            dialog.resize(max(dialog.width(), 940), max(dialog.height(), 560))
    elif file_mode in (QFileDialog.FileMode.ExistingFile, QFileDialog.FileMode.ExistingFiles):
        view = dialog.findChild(QListView, "listView")
        if view is not None:
            provider = ThumbnailIconProvider(dialog)
            model = ImageThumbnailModel(provider, dialog)
            dialog.setProxyModel(model)
            model.sourceModel().rootPathChanged.connect(provider.clear_pending)
            file_name = dialog.findChild(QLineEdit, "fileNameEdit")
            if file_name is not None:
                # Qt can restore the old filename while switching the view's root.
                model.sourceModel().rootPathChanged.connect(file_name.clear, Qt.ConnectionType.QueuedConnection)
            dialog.setViewMode(QFileDialog.ViewMode.List)
            view.setViewMode(QListView.ViewMode.IconMode)
            view.setIconSize(ICON_SIZE)
            view.setGridSize(QSize(140, ICON_SIZE.height() + view.fontMetrics().height() + 14))
            view.setItemDelegate(_ThumbnailTileDelegate(view))
            view.setResizeMode(QListView.ResizeMode.Adjust)
            view.setMovement(QListView.Movement.Static)
            view.setUniformItemSizes(True)
            view.setLayoutMode(QListView.LayoutMode.Batched)
            view.setTextElideMode(Qt.TextElideMode.ElideMiddle)
            view.verticalScrollBar().valueChanged.connect(provider.clear_pending)
            dialog.resize(max(dialog.width(), 880), max(dialog.height(), 560))
    return dialog


def get_existing_directory(parent=None, title="Select folder", directory="", *, options=FILE_DIALOG_OPTIONS):
    dialog = _dialog(parent, title, directory, QFileDialog.FileMode.Directory, options=options)
    selected, _ = _selection(dialog)
    return selected[0] if selected else ""


def get_open_file_name(parent=None, title="Select file", directory="", name_filter="", *, options=FILE_DIALOG_OPTIONS):
    dialog = _dialog(parent, title, directory, QFileDialog.FileMode.ExistingFile, name_filter, options)
    selected, chosen_filter = _selection(dialog)
    return (selected[0] if selected else "", chosen_filter)


def get_open_file_names(parent=None, title="Select files", directory="", name_filter="", *, options=FILE_DIALOG_OPTIONS):
    dialog = _dialog(parent, title, directory, QFileDialog.FileMode.ExistingFiles, name_filter, options)
    return _selection(dialog)


def get_save_file_name(parent=None, title="Save file", directory="", name_filter="", *, options=FILE_DIALOG_OPTIONS):
    dialog = _dialog(parent, title, directory, QFileDialog.FileMode.AnyFile, name_filter, options, save=True)
    selected, chosen_filter = _selection(dialog)
    return (selected[0] if selected else "", chosen_filter)


def _selection(dialog):
    try:
        if dialog.exec() == QDialog.DialogCode.Accepted:
            return dialog.selectedFiles(), dialog.selectedNameFilter()
        return [], ""
    finally:
        dialog.deleteLater()
