"""Native crop-review interactions using local image fixtures."""
import os
from threading import Event
from time import monotonic, sleep

from PIL import Image, ImageDraw
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from sdxl_trainer.crop_review import CropReviewDialog
from sdxl_trainer import crop_review
from sdxl_trainer.captioning import CaptionConfig, CaptionError
from sdxl_trainer.dataset import DatasetProject
from sdxl_trainer.crop_sessions import create_session, load_session, save_session


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


def _wait_for_preview(qt_app, dialog):
    deadline = monotonic() + 3
    while dialog.final_canvas.pixmap.isNull() and monotonic() < deadline:
        qt_app.processEvents()
        sleep(0.005)
    assert not dialog.final_canvas.pixmap.isNull(), dialog.detail.text()


def _wait_until(qt_app, predicate):
    deadline = monotonic() + 3
    while not predicate() and monotonic() < deadline:
        qt_app.processEvents()
        sleep(0.005)
    assert predicate()
    qt_app.processEvents()


def _click_image(dialog, item, modifiers=Qt.KeyboardModifier.NoModifier):
    dialog.image_list.scrollToItem(item)
    position = dialog.image_list.visualItemRect(item).center()
    QTest.mouseClick(dialog.image_list.viewport(), Qt.MouseButton.LeftButton, modifiers, position)


def _saved_review(tmp_path, count=3):
    project = DatasetProject.create(tmp_path / "draft")
    paths = []
    for index in range(count):
        path = tmp_path / f"original-{index}.png"
        Image.new("RGB", (1200, 1000), (40 + index, 80, 130)).save(path)
        paths.append(path)
    sources = project.scan_crop_sources(paths)
    state = create_session(project, sources, "crop", "#203040", True)
    return project, sources, state


def test_save_resume_keeps_pending_crops_approvals_and_backdrop(qt_app, tmp_path):
    project, sources, state = _saved_review(tmp_path)
    original_bytes = {source.path: source.path.read_bytes() for source in sources}
    dialog = CropReviewDialog(sources, "crop", "#203040", allow_upscale=True, session_state=state,
                              save_callback=lambda snapshot: save_session(project, snapshot))
    dialog.show()
    _wait_for_preview(qt_app, dialog)
    dialog.crop_height.setValue(850)
    dialog.bucket_choice.setCurrentIndex(dialog.bucket_choice.findText("1152 × 896"))
    _wait_for_preview(qt_app, dialog)
    dialog.approve_button.click()
    _wait_for_preview(qt_app, dialog)
    dialog.crop_width.setValue(1100)
    dialog.backdrop_slider.setValue(180)
    dialog.save_button.click()
    saved = load_session(project)
    assert [row["status"] for row in saved["rows"]] == ["Approved", "Pending", "Pending"]
    assert saved["rows"][0]["box"] == [0, 0, 1200, 850]
    assert saved["rows"][0]["bucket"] == [1152, 896]
    assert saved["rows"][1]["box"] == [0, 0, 1100, 1000]
    assert saved["backdrop"] == 180
    assert saved["current"] == saved["rows"][1]["id"]
    assert dialog.import_button.isEnabled()
    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    assert not dialog.isVisible()
    resumed = CropReviewDialog((), "pad", "#000000", allow_upscale=False, session_state=load_session(project))
    resumed.show()
    try:
        _wait_for_preview(qt_app, resumed)
        assert resumed._current == 1
        assert resumed.crop_width.value() == 1100
        assert resumed._images[0].status == "Approved"
        assert resumed._fit == "crop" and resumed._background == "#203040" and resumed._allow_upscale
        assert resumed.backdrop_slider.value() == 180
        assert len(resumed.approved_crops) == 1 and resumed.import_button.isEnabled()
        resumed.accept()
        assert resumed.result() == QDialog.DialogCode.Accepted
    finally:
        resumed.close()
    assert not project.entries
    assert all(path.read_bytes() == data for path, data in original_bytes.items())


def test_saved_review_hides_imported_rows_and_resumes_next_visible_image(qt_app, tmp_path):
    project, sources, state = _saved_review(tmp_path)
    state["rows"][0]["status"] = "Imported"
    state["current"] = state["rows"][0]["id"]
    state["rows"][1]["status"] = "Approved"
    dialog = CropReviewDialog((), "crop", "#000000", allow_upscale=True, session_state=state)
    dialog.show()
    try:
        _wait_for_preview(qt_app, dialog)
        assert dialog._items[0].isHidden()
        assert dialog._current == 1
        assert len(dialog.session_state["rows"]) == 3
        assert len(dialog.approved_crops) == 1
        assert "1 imported" in dialog.summary.text()
        assert dialog.import_button.isEnabled()
    finally:
        dialog.close()


def test_esc_flushes_typed_crop_dimension_before_saving(qt_app, tmp_path):
    project, sources, state = _saved_review(tmp_path, 1)
    dialog = CropReviewDialog(sources, "crop", "#000000", allow_upscale=True, session_state=state,
                              save_callback=lambda snapshot: save_session(project, snapshot))
    dialog.show()
    _wait_for_preview(qt_app, dialog)
    dialog.crop_width.lineEdit().setText("900")
    assert dialog.crop_width.value() == 1200
    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    assert not dialog.isVisible()
    assert load_session(project)["rows"][0]["box"] == [0, 0, 900, 1000]
    assert not dialog._preview_timer.isActive()


def test_crop_autosave_flushes_on_close_and_save_failure_keeps_review_open(qt_app, tmp_path):
    project, sources, state = _saved_review(tmp_path, 1)
    snapshots = []
    def save(snapshot):
        snapshots.append(snapshot)
    dialog = CropReviewDialog(sources, "crop", "#000000", allow_upscale=True, session_state=state, save_callback=save)
    dialog.show()
    _wait_for_preview(qt_app, dialog)
    dialog.crop_height.setValue(900)
    _wait_until(qt_app, lambda: snapshots and snapshots[-1]["rows"][0]["box"][-1] == 900)
    dialog.approve_button.click()
    def fail(snapshot):
        raise OSError("disk full")
    dialog._save_callback = fail
    dialog.accept()
    assert dialog.isVisible()
    assert "disk full" in dialog.save_status.text()
    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    assert dialog.isVisible()
    dialog._save_callback = save
    dialog.close()
    assert not dialog.isVisible()
    assert snapshots[-1]["rows"][0]["status"] == "Approved"


def test_enlarged_editor_esc_keeps_edits_and_backdrop_never_changes_training_pixels(qt_app, tmp_path):
    project, sources, state = _saved_review(tmp_path, 1)
    dialog = CropReviewDialog(sources, "crop", "#203040", allow_upscale=True, session_state=state)
    dialog.show()
    _wait_for_preview(qt_app, dialog)
    errors = []
    def edit_enlarged():
        try:
            enlarged = dialog.enlarged_dialog
            assert enlarged is not None and not dialog._final_preview_widget.isVisible()
            dialog.crop_height.setValue(800)
            _wait_for_preview(qt_app, dialog)
            before = dialog.final_canvas.pixmap.toImage().copy()
            dialog.backdrop_slider.setValue(225)
            assert dialog.source_canvas.grab().toImage().pixelColor(0, 0).red() == 225
            assert dialog.final_canvas.pixmap.toImage() == before
            dialog.reset_backdrop_button.click()
            assert dialog.backdrop_slider.value() == 10
            assert dialog.final_canvas.pixmap.toImage() == before
        except Exception as exc:
            errors.append(exc)
        finally:
            QTest.keyClick(dialog.enlarged_dialog, Qt.Key.Key_Escape)
    QTimer.singleShot(0, edit_enlarged)
    dialog.enlarge_button.click()
    try:
        assert not errors, errors
        assert dialog.isVisible() and dialog.enlarged_dialog is None
        assert dialog.crop_height.value() == 800
        assert dialog.source_canvas.box == (0, 0, 1200, 800)
        assert dialog._preview_panel.parent() is dialog._splitter
        assert dialog._final_preview_widget.isVisible()
    finally:
        dialog.close()


def test_reload_changed_source_resets_only_current_crop_and_regroups_dimensions(qt_app, tmp_path):
    project, sources, state = _saved_review(tmp_path, 2)
    state["rows"][0]["status"] = state["rows"][1]["status"] = "Approved"
    state["rows"][1]["box"] = [0, 40, 1200, 950]
    Image.new("RGB", (1000, 1200), "white").save(sources[0].path)
    dialog = CropReviewDialog((), "crop", "#000000", allow_upscale=True, session_state=state)
    dialog.show()
    try:
        _wait_until(qt_app, lambda: bool(dialog._images[0].error))
        assert dialog._images[0].status == "Pending"
        assert not dialog.approve_button.isEnabled()
        dialog.reload_source_button.click()
        _wait_for_preview(qt_app, dialog)
        assert dialog._images[0].box == (0, 0, 1000, 1200)
        assert dialog._images[0].source.identity != sources[0].identity
        assert dialog._images[0].status == "Pending"
        assert dialog.image_list.topLevelItem(0).text(0) == "1000 × 1200"
        assert dialog._images[1].box == (0, 40, 1200, 950) and dialog._images[1].status == "Approved"
    finally:
        dialog.close()


def test_source_zoom_uses_original_pixels_and_scrolls_without_changing_crop(qt_app, tmp_path):
    project = DatasetProject.create(tmp_path / "draft")
    original = tmp_path / "portrait.png"
    Image.new("RGB", (2400, 3000), "steelblue").save(original)
    sources = project.scan_crop_sources([original])
    dialog = CropReviewDialog(sources, "crop", "#000000", allow_upscale=True)
    dialog.show()
    try:
        _wait_for_preview(qt_app, dialog)
        box = dialog.source_canvas.box
        assert dialog.source_canvas.pixmap.height() == 2048
        preview = dialog.final_canvas.pixmap.toImage().copy()
        dialog.zoom_choice.setCurrentText("200%")
        qt_app.processEvents()
        assert dialog.source_canvas.pixmap.size().toTuple() == (2400, 3000)
        assert dialog.source_scroll.horizontalScrollBar().maximum() > 0
        assert dialog.source_scroll.verticalScrollBar().maximum() > 0
        dialog.resize(dialog.width() + 250, dialog.height() + 200)
        _wait_until(qt_app, lambda: dialog.source_canvas.size() == dialog.source_scroll.viewport().size() * 2)
        dialog.zoom_choice.setCurrentText("Source pixels")
        assert dialog.source_canvas.size().toTuple() == (2416, 3016)
        dialog.resize(dialog.width() - 100, dialog.height() - 100)
        qt_app.processEvents()
        assert dialog.source_canvas.size().toTuple() == (2416, 3016)
        assert dialog.source_canvas.box == box
        assert dialog.final_canvas.pixmap.toImage() == preview
        dialog.zoom_choice.setCurrentText("Fit")
        qt_app.processEvents()
        assert dialog.source_scroll.widgetResizable()
        assert dialog.source_canvas.box == box
    finally:
        dialog.close()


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
        assert not dialog.suggest_button.isEnabled()
        assert not dialog.auto_approve_suggestions.isChecked()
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
        assert dialog.import_button.isEnabled()  # Other approved images can be imported now.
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


def test_vision_crop_proposal_requires_review_and_keeps_ui_responsive(qt_app, tmp_path, monkeypatch):
    project = DatasetProject.create(tmp_path / "draft")
    path = tmp_path / "image.png"
    Image.new("RGB", (1024, 1024), "green").save(path)
    sources = project.scan_crop_sources([path])
    monkeypatch.setattr(CaptionConfig, "validate", lambda self: [])
    started, release = Event(), Event()
    calls = []

    class Server:
        def __init__(self, config):
            calls.append(("config", config.temperature))

        def start(self, cancel):
            calls.append("start")

        def suggest_crop(self, image, cancel):
            assert image.size == (1024, 1024) and image.mode == "RGB"
            started.set()
            assert release.wait(3)
            return (40, 64, 980, 960)

        def stop(self):
            calls.append("stop")

    monkeypatch.setattr(crop_review, "CaptionServer", Server)
    config = CaptionConfig(temperature=0.4)
    dialog = CropReviewDialog(sources, "crop", "#000000", allow_upscale=True, caption_config=config)
    config.temperature = 1.0
    dialog.show()
    try:
        _wait_for_preview(qt_app, dialog)
        dialog.approve_button.click()
        assert dialog.import_button.isEnabled()
        dialog.suggest_button.click()
        _wait_until(qt_app, started.is_set)
        assert not dialog.image_list.isEnabled()
        assert not dialog.crop_height.isEnabled()
        assert not dialog.auto_approve_suggestions.isEnabled()
        assert not dialog.import_button.isEnabled()
        assert dialog.cancel_suggestion_button.isEnabled()
        release.set()
        _wait_until(qt_app, lambda: dialog._suggestion_task is None)
        _wait_for_preview(qt_app, dialog)
        assert dialog.source_canvas.box == (40, 64, 980, 960)
        assert dialog.crop_width.value() == 940
        assert dialog.image_list.topLevelItem(0).child(0).text(1) == "Pending"
        assert dialog.approved_crops == ()
        assert calls == [("config", 0.4), "start", "stop"]
        assert "Review" in dialog.suggestion_status.text()
        assert dialog.image_list.isEnabled()
        assert not dialog.import_button.isEnabled()
    finally:
        release.set()
        if dialog._suggestion_task is not None:
            _wait_until(qt_app, lambda: dialog._suggestion_task is None)
        dialog.close()


@pytest.mark.parametrize("auto_approve,allow_upscale", [(False, False), (True, False), (True, True)])
def test_vision_crop_batch_uses_selected_originals_and_optional_approval(
    qt_app, tmp_path, monkeypatch, auto_approve, allow_upscale,
):
    project = DatasetProject.create(tmp_path / "draft")
    fixtures = [("first.png", (1920, 1080), "red"), ("untouched.png", (1920, 1080), "blue"),
                ("portrait.png", (1080, 1920), "green"), ("small.png", (1024, 1024), "yellow")]
    paths = []
    for name, size, color in fixtures:
        path = tmp_path / name
        Image.new("RGB", size, color).save(path)
        paths.append(path)
    sources = project.scan_crop_sources(paths)
    monkeypatch.setattr(CaptionConfig, "validate", lambda self: [])
    calls = []
    boxes = {(1920, 1080): (0, 100, 1900, 1080), (1080, 1920): (100, 0, 1080, 1900),
             (1024, 1024): (0, 200, 1024, 800)}

    class Server:
        def __init__(self, config):
            calls.append("create")

        def start(self, cancel):
            calls.append("start")

        def suggest_crop(self, image, cancel):
            assert image.mode == "RGB"
            calls.append(image.size)
            return boxes[image.size]

        def stop(self):
            calls.append("stop")

    monkeypatch.setattr(crop_review, "CaptionServer", Server)
    dialog = CropReviewDialog(sources, "crop", "#000000", allow_upscale=allow_upscale,
                              caption_config=CaptionConfig())
    dialog.show()
    try:
        _wait_for_preview(qt_app, dialog)
        assert not dialog.auto_approve_suggestions.isChecked()
        first, untouched, portrait, small = dialog._items
        _click_image(dialog, untouched)
        _wait_for_preview(qt_app, dialog)
        dialog.crop_height.setValue(900)
        _wait_for_preview(qt_app, dialog)
        dialog.approve_button.click()
        original_untouched = dialog._images[1].box
        _click_image(dialog, first)
        _click_image(dialog, portrait, Qt.KeyboardModifier.ControlModifier)
        _click_image(dialog, small, Qt.KeyboardModifier.ControlModifier)
        _wait_for_preview(qt_app, dialog)
        assert sorted(dialog._selected()) == [0, 2, 3]
        assert "3 selected" in dialog.suggest_button.toolTip()
        dialog.auto_approve_suggestions.setChecked(auto_approve)
        dialog.suggest_button.click()
        _wait_until(qt_app, lambda: dialog._suggestion_task is None)
        _wait_for_preview(qt_app, dialog)
        assert calls == ["create", "start", (1920, 1080), (1080, 1920), (1024, 1024), "stop"]
        assert [row.box for row in dialog._images] == [boxes[(1920, 1080)], original_untouched,
                                                     boxes[(1080, 1920)], boxes[(1024, 1024)]]
        allowed_status = "Approved" if auto_approve else "Pending"
        small_status = "Approved" if auto_approve and allow_upscale else "Pending"
        assert [item.text(1) for item in dialog._items] == [allowed_status, "Approved", allowed_status, small_status]
        assert dialog.import_button.isEnabled()  # The untouched image remains approved.
        assert dialog.isVisible()
        if auto_approve and not allow_upscale:
            assert "1 stay pending because upscaling is off" in dialog.suggestion_status.text()
            assert not dialog.approve_button.isEnabled()
    finally:
        if dialog._suggestion_task is not None:
            _wait_until(qt_app, lambda: dialog._suggestion_task is None)
        dialog.close()


@pytest.mark.parametrize("failure", ["error", "invalid"])
def test_vision_crop_batch_failure_keeps_all_existing_crops_and_approvals(qt_app, tmp_path, monkeypatch, failure):
    project = DatasetProject.create(tmp_path / "draft")
    paths = [tmp_path / name for name in ("first.png", "failed.png")]
    for path in paths:
        Image.new("RGB", (1920, 1080), "green").save(path)
    sources = project.scan_crop_sources(paths)
    monkeypatch.setattr(CaptionConfig, "validate", lambda self: [])
    calls = []

    class Server:
        def __init__(self, config):
            pass

        def start(self, cancel):
            pass

        def suggest_crop(self, image, cancel):
            calls.append("suggest")
            if len(calls) == 1:
                return (0, 50, 1920, 1030)
            if failure == "error":
                raise CaptionError("The model did not return a valid tool call.")
            return (0, 0, 9000, 9000)

        def stop(self):
            calls.append("stop")

    monkeypatch.setattr(crop_review, "CaptionServer", Server)
    dialog = CropReviewDialog(sources, "crop", "#000000", allow_upscale=True, caption_config=CaptionConfig())
    dialog.show()
    try:
        _wait_for_preview(qt_app, dialog)
        dialog.crop_height.setValue(1000)
        _wait_for_preview(qt_app, dialog)
        dialog.approve_button.click()
        before = [(row.box, row.status) for row in dialog._images]
        dialog.image_list.setFocus()
        QTest.keyClick(dialog.image_list, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        assert sorted(dialog._selected()) == [0, 1]
        dialog.auto_approve_suggestions.setChecked(True)
        dialog.suggest_button.click()
        _wait_until(qt_app, lambda: dialog._suggestion_task is None)
        assert calls == ["suggest", "suggest", "stop"]
        assert [(row.box, row.status) for row in dialog._images] == before
        assert "failed.png" in dialog.suggestion_status.text()
        assert "Previous crops and approvals were kept" in dialog.suggestion_status.text()
    finally:
        if dialog._suggestion_task is not None:
            _wait_until(qt_app, lambda: dialog._suggestion_task is None)
        dialog.close()


def test_vision_crop_batch_cancel_keeps_completed_and_current_images_unchanged(qt_app, tmp_path, monkeypatch):
    project = DatasetProject.create(tmp_path / "draft")
    paths = [tmp_path / f"image-{index}.png" for index in range(2)]
    for path in paths:
        Image.new("RGB", (1920, 1080), "green").save(path)
    sources = project.scan_crop_sources(paths)
    monkeypatch.setattr(CaptionConfig, "validate", lambda self: [])
    second_started = Event()
    calls = []

    class Server:
        def __init__(self, config):
            pass

        def start(self, cancel):
            pass

        def suggest_crop(self, image, cancel):
            calls.append("suggest")
            if len(calls) == 2:
                second_started.set()
                assert cancel.wait(3)
            return (0, 50, 1920, 1030)

        def stop(self):
            calls.append("stop")

    monkeypatch.setattr(crop_review, "CaptionServer", Server)
    dialog = CropReviewDialog(sources, "crop", "#000000", allow_upscale=True, caption_config=CaptionConfig())
    dialog.show()
    try:
        _wait_for_preview(qt_app, dialog)
        dialog.approve_button.click()
        before = [(row.box, row.status) for row in dialog._images]
        dialog.image_list.selectAll()
        dialog.auto_approve_suggestions.setChecked(True)
        dialog.suggest_button.click()
        _wait_until(qt_app, second_started.is_set)
        assert "2/2" in dialog.suggestion_status.text()
        dialog.cancel_suggestion_button.click()
        _wait_until(qt_app, lambda: dialog._suggestion_task is None)
        assert calls == ["suggest", "suggest", "stop"]
        assert [(row.box, row.status) for row in dialog._images] == before
        assert dialog.isVisible()
        assert "Previous crops and approvals were kept" in dialog.suggestion_status.text()
    finally:
        if dialog._suggestion_task is not None:
            dialog.cancel_suggestion_button.click()
            _wait_until(qt_app, lambda: dialog._suggestion_task is None)
        dialog.close()


@pytest.mark.parametrize("pending_edit", [False, True])
def test_failed_vision_crop_preserves_existing_crop(qt_app, tmp_path, monkeypatch, pending_edit):
    project = DatasetProject.create(tmp_path / "draft")
    path = tmp_path / "image.png"
    Image.new("RGB", (1024, 1024), "green").save(path)
    sources = project.scan_crop_sources([path])
    monkeypatch.setattr(CaptionConfig, "validate", lambda self: [])
    stopped = []

    class Server:
        def __init__(self, config):
            pass

        def start(self, cancel):
            pass

        def suggest_crop(self, image, cancel):
            raise CaptionError("The model did not return a valid tool call.")

        def stop(self):
            stopped.append(True)

    monkeypatch.setattr(crop_review, "CaptionServer", Server)
    dialog = CropReviewDialog(sources, "crop", "#000000", allow_upscale=True, caption_config=CaptionConfig())
    dialog.show()
    try:
        _wait_for_preview(qt_app, dialog)
        dialog.crop_height.setValue(900)
        box = dialog.source_canvas.box
        if not pending_edit:
            _wait_for_preview(qt_app, dialog)
            dialog.approve_button.click()
        dialog.suggest_button.click()
        _wait_until(qt_app, lambda: dialog._suggestion_task is None)
        _wait_for_preview(qt_app, dialog)
        assert dialog.source_canvas.box == box
        assert dialog.approve_button.isEnabled()
        assert [crop.box for crop in dialog.approved_crops] == ([] if pending_edit else [box])
        assert stopped == [True]
        assert "valid tool call" in dialog.suggestion_status.text()
        assert dialog.import_button.isEnabled() is not pending_edit
    finally:
        dialog.close()


@pytest.mark.parametrize("exit_method", ["cancel-suggestion", "escape", "window-close"])
def test_vision_crop_cancel_waits_for_model_unload(qt_app, tmp_path, monkeypatch, exit_method):
    project = DatasetProject.create(tmp_path / "draft")
    path = tmp_path / "image.png"
    Image.new("RGB", (1024, 1024), "green").save(path)
    sources = project.scan_crop_sources([path])
    monkeypatch.setattr(CaptionConfig, "validate", lambda self: [])
    started, unloading, unloaded = Event(), Event(), Event()

    class Server:
        def __init__(self, config):
            pass

        def start(self, cancel):
            pass

        def suggest_crop(self, image, cancel):
            started.set()
            assert cancel.wait(3)
            return (0, 100, 1024, 900)

        def stop(self):
            unloading.set()
            assert unloaded.wait(3)

    monkeypatch.setattr(crop_review, "CaptionServer", Server)
    dialog = CropReviewDialog(sources, "crop", "#000000", allow_upscale=True, caption_config=CaptionConfig())
    dialog.show()
    try:
        _wait_for_preview(qt_app, dialog)
        dialog.suggest_button.click()
        _wait_until(qt_app, started.is_set)
        if exit_method == "escape":
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
        elif exit_method == "window-close":
            dialog.close()
        else:
            dialog.cancel_suggestion_button.click()
        _wait_until(qt_app, unloading.is_set)
        assert dialog.isVisible()
        assert dialog._suggestion_task is not None
        unloaded.set()
        _wait_until(qt_app, lambda: dialog._suggestion_task is None)
        assert dialog.source_canvas.box == (0, 0, 1024, 1024)
        assert dialog.isVisible() is (exit_method == "cancel-suggestion")
        assert dialog.approved_crops == ()
        if exit_method == "cancel-suggestion":
            assert dialog.suggest_button.isEnabled()
            assert "cancelled" in dialog.suggestion_status.text()
    finally:
        unloaded.set()
        if dialog._suggestion_task is not None:
            _wait_until(qt_app, lambda: dialog._suggestion_task is None)
        dialog.close()
