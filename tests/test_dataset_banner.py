"""Dataset import controls remain reachable and use only the active method's color."""
import pytest
from PIL import Image
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QLabel, QPushButton

from sdxl_trainer import app as desktop
from sdxl_trainer.dataset import DatasetProject
from test_ui import qt_app, wait_until, window


def banner_widget(window, widget_type, text):
    return next(widget for widget in window.pages.widget(0).findChildren(widget_type)
                if widget.text() == text)


@pytest.mark.parametrize("size", [(1320, 900), (720, 520)])
def test_dataset_banner_order_and_reachability(window, qt_app, size):
    window.resize(*size)
    qt_app.processEvents()
    page = window.pages.widget(0)
    assert (window.width(), window.height()) == size
    assert banner_widget(window, QLabel, "Import and crop, describe and tag, study, then, "
                         "finalize a snapshot of the dataset.").isVisible()

    def bounds(widget):
        return widget.rect().translated(widget.mapTo(page.widget(), QPoint()))

    buttons = [banner_widget(window, QPushButton, label)
               for label in ("New Project", "Open Project", "Fully Purge Project", "Import Files", "Import Folder")]
    method = banner_widget(window, QLabel, "Method:")
    color = banner_widget(window, QLabel, "Pad Color:")
    controls = [method, window.fit, color, window.background, window.recursive, window.allow_upscale,
                window.review_crops, *buttons[-2:]]
    assert [toggle.text() for toggle in controls[4:7]] == ["Include Sub-Folders", "Allow Up-Scaling", "Review Crops"]
    assert [window.fit.itemText(i) for i in range(window.fit.count())] == ["Crop", "Pad"]
    assert [window.fit.itemData(i) for i in range(window.fit.count())] == ["crop", "pad"]
    assert window.background.width() >= window.background.fontMetrics().horizontalAdvance("#000000") + 16
    assert window.resume_crops_button.text() == "Resume Crops"
    boxes = [bounds(widget) for widget in controls]
    assert all(left.right() < right.left() for left, right in zip(boxes, boxes[1:]))
    assert max(box.center().y() for box in boxes) - min(box.center().y() for box in boxes) <= 1
    assert max(bounds(button).bottom() for button in buttons[:3]) < min(box.top() for box in boxes)
    resume = bounds(window.resume_crops_button)
    assert resume.top() > max(box.bottom() for box in boxes) and resume.right() == boxes[-1].right()
    for control in controls:
        page.ensureWidgetVisible(control, 1, 1)
        qt_app.processEvents()
        assert page.viewport().rect().contains(control.mapTo(page.viewport(), control.rect().center()))


def test_pad_color_follows_method_across_import_actions(window, qt_app, tmp_path, monkeypatch):
    project = DatasetProject.create(tmp_path / "draft")
    window.set_project(project)
    sources = tmp_path / "sources"
    nested = sources / "nested"
    nested.mkdir(parents=True)
    source = nested / "transparent.png"
    Image.new("RGBA", (64, 64), (255, 255, 255, 0)).save(source)
    monkeypatch.setattr(desktop.file_dialogs, "get_open_file_names", lambda *a, **kw: ([str(source)], ""))
    monkeypatch.setattr(desktop.file_dialogs, "get_existing_directory", lambda *a, **kw: str(sources))
    color = banner_widget(window, QLabel, "Pad Color:")
    files = banner_widget(window, QPushButton, "Import Files")
    folder = banner_widget(window, QPushButton, "Import Folder")
    assert window.fit.currentData() == "crop" and window.background.text() == "#000000"
    assert not color.isEnabled() and not window.background.isEnabled()
    window.fit.setCurrentIndex(window.fit.findData("pad"))
    assert color.isEnabled() and window.background.isEnabled()
    window.background.setText("#235678")
    window.fit.setCurrentIndex(window.fit.findData("crop"))
    assert not color.isEnabled() and not window.background.isEnabled()

    window.review_crops.setChecked(False)
    window.allow_upscale.setChecked(True)
    files.click()
    wait_until(qt_app, lambda: window.task is None)
    assert len(project.entries) == 1
    assert (project.entries[0].fit, project.entries[0].background) == ("crop", "#000000")
    with Image.open(project.image_path(1)) as image:
        assert image.getpixel((0, 0)) == (0, 0, 0)

    window.fit.setCurrentIndex(window.fit.findData("pad"))
    assert window.background.text() == "#235678"
    window.recursive.setChecked(True)
    folder.click()
    wait_until(qt_app, lambda: window.task is None)
    assert len(project.entries) == 2
    assert (project.entries[1].fit, project.entries[1].background) == ("pad", "#235678")
    with Image.open(project.image_path(2)) as image:
        assert image.getpixel((0, 0)) == (35, 86, 120)

    reviewed = []
    monkeypatch.setattr(window, "review_import_crops", lambda *args: reviewed.append(args))
    window.review_crops.setChecked(True)
    folder.click()
    assert reviewed[-1] == (project, [str(sources)], "pad", "#235678", True, True)
    window.background.setText("invalid color")
    window.fit.setCurrentIndex(window.fit.findData("crop"))
    files.click()
    assert reviewed[-1] == (project, [str(source)], "crop", "#000000", True, True)
    assert not window.test_errors
