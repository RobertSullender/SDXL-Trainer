"""Native crop-review interactions using local image fixtures."""
import os
from time import monotonic, sleep

from PIL import Image, ImageDraw
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from sdxl_trainer.crop_review import CropReviewDialog
from sdxl_trainer.dataset import DatasetProject


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


def _wait_for_preview(qt_app, dialog):
    deadline = monotonic() + 3
    while dialog.final_canvas.pixmap.isNull() and monotonic() < deadline:
        qt_app.processEvents()
        sleep(0.005)
    assert not dialog.final_canvas.pixmap.isNull(), dialog.detail.text()


def _click_image(dialog, item, modifiers=Qt.KeyboardModifier.NoModifier):
    dialog.image_list.scrollToItem(item)
    position = dialog.image_list.visualItemRect(item).center()
    QTest.mouseClick(dialog.image_list.viewport(), Qt.MouseButton.LeftButton, modifiers, position)


def test_crop_review_batches_only_selected_matching_images(qt_app, tmp_path):
    expected = (
        ("a.png", (1920, 1080), (0, 960, 1919, 1079)),
        ("b.png", (1920, 1080), (0, 960, 1919, 1079)),
        ("c.png", (1920, 1080), (0, 0, 1919, 119)),
        ("d.png", (1080, 1920), (0, 0, 1079, 119)),
    )
    project = DatasetProject.create(tmp_path / "draft")
    paths = []
    for name, size, watermark in expected:
        image = Image.new("RGB", size, "steelblue")
        ImageDraw.Draw(image).rectangle(watermark, fill="red")
        path = tmp_path / name
        image.save(path)
        paths.append(path)
    sources = project.scan_crop_sources(paths)
    dialog = CropReviewDialog(sources, "crop", "#000000", allow_upscale=True)
    dialog.show()
    try:
        _wait_for_preview(qt_app, dialog)
        landscape = dialog.image_list.topLevelItem(0)
        portrait = dialog.image_list.topLevelItem(1)
        assert landscape.text(0) == "1920 × 1080"
        assert portrait.text(0) == "1080 × 1920"
        first, second, third = [landscape.child(index) for index in range(3)]
        fourth = portrait.child(0)
        assert not dialog.import_button.isEnabled()
        dialog.match_button.click()
        assert dialog.image_list.selectedItems() == [first, second, third]
        _click_image(dialog, fourth, Qt.KeyboardModifier.ControlModifier)
        _wait_for_preview(qt_app, dialog)
        assert not dialog.approve_selected_button.isEnabled()

        _click_image(dialog, first)
        _click_image(dialog, second, Qt.KeyboardModifier.ShiftModifier)
        _wait_for_preview(qt_app, dialog)
        assert dialog.image_list.selectedItems() == [first, second]
        canvas = dialog.source_canvas
        bounds = canvas.image_rect()
        edge = QPointF(bounds.center().x(), bounds.bottom()).toPoint()
        drag_to = QPointF(bounds.center().x(), bounds.bottom() - bounds.height() / 9).toPoint()
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=edge)
        QTest.mouseMove(canvas, drag_to)
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=drag_to)
        _wait_for_preview(qt_app, dialog)
        assert abs(dialog.crop_height.value() - 960) <= sources[0].height / bounds.height() * 2
        dialog.crop_height.setValue(dialog.crop_height.value() - 1)
        dialog.crop_height.setValue(960)
        _wait_for_preview(qt_app, dialog)
        shared_box = canvas.box
        assert shared_box == (0, 0, 1920, 960)
        assert dialog.final_canvas.pixmap.toImage().pixelColor(735, 352).name() == "#4682b4"
        QTest.keyClick(dialog, Qt.Key.Key_Return)
        assert first.text(1) == second.text(1) == "Pending"
        dialog.approve_selected_button.click()
        _wait_for_preview(qt_app, dialog)
        assert first.text(1) == second.text(1) == "Approved"
        assert third.text(1) == fourth.text(1) == "Pending"

        assert dialog.image_list.currentItem() is third
        assert dialog.crop_height.value() == 1080
        dialog.crop_height.setValue(960)
        dialog.bucket_choice.setCurrentIndex(dialog.bucket_choice.findText("1344 × 768"))
        _wait_for_preview(qt_app, dialog)
        assert dialog.final_canvas.pixmap.size().toTuple() == (1344, 768)
        three_box = canvas.box
        dialog.approve_button.click()
        assert dialog.image_list.currentItem() is fourth
        dialog.skip_button.click()
        assert dialog.import_button.isEnabled()
        assert [crop.source.path for crop in dialog.approved_crops] == paths[:3]
        assert [crop.box for crop in dialog.approved_crops] == [shared_box, shared_box, three_box]
        assert dialog.approved_crops[-1].bucket == (1344, 768)

        _click_image(dialog, third)
        _wait_for_preview(qt_app, dialog)
        dialog.reset_button.click()
        assert third.text(1) == "Pending"
        assert not dialog.import_button.isEnabled()
        QTest.keyClick(dialog, Qt.Key.Key_Escape)
        assert dialog.result() == QDialog.DialogCode.Rejected
        assert not project.entries
    finally:
        dialog.close()


def test_crop_review_uses_bucket_and_fit_to_gate_upscaling(qt_app, tmp_path):
    project = DatasetProject.create(tmp_path / "draft")
    path = tmp_path / "image.png"
    Image.new("RGB", (1024, 800), "green").save(path)
    sources = project.scan_crop_sources([path])
    dialog = CropReviewDialog(sources, "pad", "#001122", allow_upscale=False)
    dialog.show()
    try:
        _wait_for_preview(qt_app, dialog)
        assert "Upscaling is off" in dialog.detail.text()
        assert not dialog.approve_button.isEnabled()
        dialog.bucket_choice.setCurrentIndex(dialog.bucket_choice.findText("896 × 1152"))
        _wait_for_preview(qt_app, dialog)
        assert dialog.approve_button.isEnabled()
        pixmap = dialog.final_canvas.pixmap.toImage()
        assert (pixmap.width(), pixmap.height()) == (896, 1152)
        assert pixmap.pixelColor(0, 0).name() == "#001122"
        assert pixmap.pixelColor(448, 576).name() == "#008000"
        dialog.approve_button.click()
        QTest.keyClick(dialog, Qt.Key.Key_Return)
        assert dialog.isVisible()
        dialog.import_button.click()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert [crop.bucket for crop in dialog.approved_crops] == [(896, 1152)]
    finally:
        dialog.close()
