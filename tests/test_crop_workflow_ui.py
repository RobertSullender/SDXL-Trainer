"""Project-scoped crop workflow checks using disposable sources and Qt dialogs."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys
from threading import Event

from PIL import Image
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QThread, QTimer
from PySide6.QtWidgets import QDialog, QMessageBox

from test_ui import attach_ui_counter, qt_app, ui_token_counter, wait_until
from sdxl_trainer import app as desktop
from sdxl_trainer.captioning import CaptionConfig
from sdxl_trainer.crop_sessions import create_session, load_session, save_session, source_from_dict
from sdxl_trainer.dataset import ApprovedCrop, BUCKETS, DatasetProject


@pytest.fixture
def ui(qt_app, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(desktop, "projects_dir", lambda: tmp_path / "projects")
    monkeypatch.setattr(desktop.Window, "request_token_count", lambda self: None)
    errors, exceptions = [], []
    monkeypatch.setattr(desktop.Window, "error", lambda self, text: errors.append(str(text)))
    monkeypatch.setattr(sys, "excepthook", lambda *args: exceptions.append(args))
    window = desktop.Window()
    attach_ui_counter(window)
    window.test_errors = errors
    window.show(); qt_app.processEvents()
    yield window
    if window.task:
        window.task.cancel.set()
        wait_until(qt_app, lambda: window.task is None)
    window.close(); qt_app.processEvents()
    assert not exceptions, exceptions
    monkeypatch.undo()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qt_app.processEvents()


def sources_and_project(tmp_path, count=2):
    originals = tmp_path / "originals"; originals.mkdir()
    for index in range(count):
        Image.new("RGB", (1200, 800), (50 + 30 * index, 70, 120)).save(originals / f"Photo-{index}.png")
        (originals / f"Photo-{index}.txt").write_text(f"**Description**\nOriginal caption {index}\n\n**Tags**\nTest", encoding="utf-8")
    project = DatasetProject.create(tmp_path / "draft")
    project.caption_counter = ui_token_counter()
    sources = project.scan_crop_sources([originals])
    return project, sources, {path: path.read_bytes() for path in originals.iterdir()}


def snapshot(project):
    return {path.relative_to(project.root): path.read_bytes() for path in project.root.rglob("*") if path.is_file()}


class DialogBase:
    def __init__(self, sources, fit, background, *, allow_upscale, caption_config, parent,
                 session_state=None, save_callback=None):
        self.sources = sources
        self.session_state = deepcopy(session_state)
        self.save_callback = save_callback
        self.import_button = type("Button", (), {"setText": lambda self, text: None})()

    def deleteLater(self): pass
    def setWindowTitle(self, title): self.title = title

    @property
    def approved_crops(self):
        return tuple(ApprovedCrop(source_from_dict(row["source"]), tuple(row["box"]),
                                  tuple(row["bucket"]) if row["bucket"] else None)
                     for row in self.session_state["rows"] if row["status"] == "Approved")


def test_partial_review_import_reopens_remaining_rows_and_resume_does_not_rescan(ui, qt_app, tmp_path, monkeypatch):
    project, sources, originals = sources_and_project(tmp_path)
    ui.set_project(project, created=True)
    state = create_session(project, sources, "crop", "#000000", True)
    dialogs = []
    class Review(DialogBase):
        def exec(self):
            dialogs.append(self)
            if len(dialogs) == 1:
                self.session_state["rows"][0]["status"] = "Approved"
                self.save_callback(self.session_state)
                return QDialog.DialogCode.Accepted
            assert self.session_state["rows"][0]["status"] == "Imported"
            assert self.session_state["rows"][1]["status"] == "Pending"
            self.save_callback(self.session_state)
            return QDialog.DialogCode.Rejected
    monkeypatch.setattr(desktop, "CropReviewDialog", Review)
    ui._pending_crop_review = project, state
    ui.open_crop_review()
    wait_until(qt_app, lambda: ui.task is None and len(dialogs) == 2)
    assert len(project.entries) == 1 and project.caption_body(1, "description") == "Original caption 0"
    assert ui.resume_crops_button.isEnabled()
    restored = load_session(project)
    assert [row["status"] for row in restored["rows"]] == ["Imported", "Pending"]
    monkeypatch.setattr(project, "scan_crop_sources", lambda *args, **kwargs: pytest.fail("Resume must not rescan a folder"))
    ui.review_import_crops(project, [tmp_path / "different-folder"], "pad", "#ffffff", False, False)
    assert len(dialogs) == 3 and len(project.entries) == 1
    assert all(path.read_bytes() == data for path, data in originals.items())
    assert not ui.test_errors


def test_saved_crop_review_is_available_after_window_reopens(ui, qt_app, tmp_path, monkeypatch):
    project, sources, _ = sources_and_project(tmp_path)
    ui.set_project(project, created=True)
    state = create_session(project, sources, "crop", "#000000", True)
    state["rows"][0].update(box=[80, 20, 1100, 760], status="Approved")
    state["backdrop"] = 181
    save_session(project, state)
    assert ui.save_settings()
    opened = []
    class Review(DialogBase):
        def exec(self):
            opened.append(self.session_state)
            self.save_callback(self.session_state)
            return QDialog.DialogCode.Rejected
    monkeypatch.setattr(desktop, "CropReviewDialog", Review)
    reopened = desktop.Window()
    try:
        assert reopened.project.root == project.root
        assert reopened.resume_crops_button.isEnabled()
        reopened.resume_crop_review()
        assert len(opened) == 1
        assert opened[0]["rows"][0]["box"] == [80, 20, 1100, 760]
        assert opened[0]["rows"][0]["status"] == "Approved" and opened[0]["backdrop"] == 181
    finally:
        reopened.close(); qt_app.processEvents()
    assert not ui.test_errors


def test_recrop_preserves_pending_draft_caption_and_editor(ui, qt_app, tmp_path, monkeypatch):
    project, sources, originals = sources_and_project(tmp_path, 1)
    project.import_images([sources[0].path])
    ui.set_project(project, created=True)
    ui.caption.setPlainText("Pending correction to the old caption")
    opened = []
    class Review(DialogBase):
        def exec(self):
            opened.append(deepcopy(self.session_state))
            self.session_state["rows"][0].update(box=[0, 0, 800, 800], bucket=[1024, 1024], status="Approved")
            return QDialog.DialogCode.Accepted
    monkeypatch.setattr(desktop, "CropReviewDialog", Review)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    ui.recrop_selected_image()
    wait_until(qt_app, lambda: ui.task is None)
    assert opened[0]["rows"][0]["box"] == [0, 0, 1200, 800]
    assert project.entries[0].source_crop_box == [0, 0, 800, 800]
    assert project.caption_body(1, "description") == ui.caption.toPlainText() == "Pending correction to the old caption"
    assert ui.loaded_pixmap.size().width() == ui.loaded_pixmap.size().height() == 1024
    assert ui.entry_id == 1 and ui.save_caption()
    assert project.caption_body(1, "description") == "Pending correction to the old caption"
    assert all(path.read_bytes() == data for path, data in originals.items())
    assert not ui.test_errors


@pytest.mark.parametrize("cancel_dialog", [True, False], ids=["cancel-editor", "cancel-confirmation"])
def test_canceled_recrop_keeps_existing_draft_bytes(ui, tmp_path, monkeypatch, cancel_dialog):
    project, sources, originals = sources_and_project(tmp_path, 1)
    project.import_images([sources[0].path]); ui.set_project(project, created=True)
    before = snapshot(project)
    class Review(DialogBase):
        def exec(self):
            self.session_state["rows"][0].update(box=[0, 0, 800, 800], bucket=[1024, 1024], status="Approved")
            return QDialog.DialogCode.Rejected if cancel_dialog else QDialog.DialogCode.Accepted
    monkeypatch.setattr(desktop, "CropReviewDialog", Review)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Cancel)
    ui.recrop_selected_image()
    assert ui.task is None and snapshot(project) == before
    assert all(path.read_bytes() == data for path, data in originals.items())
    assert not ui.test_errors


def test_missing_original_can_cancel_location_without_modifying_draft(ui, tmp_path, monkeypatch):
    project, sources, _ = sources_and_project(tmp_path, 1)
    project.import_images([sources[0].path]); ui.set_project(project, created=True)
    sources[0].path.unlink()
    before = snapshot(project)
    monkeypatch.setattr(desktop.file_dialogs, "get_open_file_name", lambda *args, **kwargs: ("", ""))
    monkeypatch.setattr(desktop, "CropReviewDialog", lambda *args, **kwargs: pytest.fail("No source was located"))
    ui.recrop_selected_image()
    assert ui.task is None and snapshot(project) == before
    assert not ui.test_errors


def test_recrop_restores_saved_manual_box_and_bucket(ui, tmp_path, monkeypatch):
    project, sources, _ = sources_and_project(tmp_path, 1)
    project.import_approved_crops([ApprovedCrop(sources[0], (100, 10, 1100, 700), (1216, 832))])
    ui.set_project(project, created=True)
    opened = []
    class Review(DialogBase):
        def exec(self):
            opened.append(deepcopy(self.session_state))
            return QDialog.DialogCode.Rejected
    monkeypatch.setattr(desktop, "CropReviewDialog", Review)
    ui.recrop_selected_image()
    assert opened[0]["rows"][0]["box"] == [100, 10, 1100, 700]
    assert opened[0]["rows"][0]["bucket"] == [1216, 832]
    assert not ui.test_errors


def test_legacy_project_recrop_uses_full_original_and_ignores_removed_tor_preferences(ui, tmp_path, monkeypatch):
    project, sources, _ = sources_and_project(tmp_path, 1)
    project.import_images([sources[0].path])
    manifest_path = project.root / "project.json"
    manifest = json.loads(manifest_path.read_text())
    for row in manifest["entries"]:
        for name in ("source_crop_box", "source_identity", "crop_review_id"):
            row.pop(name)
    manifest_path.write_text(json.dumps(manifest))
    project = DatasetProject.open(project.root)
    values = asdict(CaptionConfig()) | {"web_lookup_enabled": True, "web_lookup_proxy_port": 9999, "temperature": 0.61}
    (project.root / "caption-prompts.json").write_text(json.dumps(values))
    caption_before = project.caption_body(1, "description")
    ui.set_project(project)
    assert not any(name.startswith("web_lookup") for name in ui.caption_form.controls)
    assert not hasattr(ui, "web_lookup") and not hasattr(ui, "lookup_sources_button") and not hasattr(ui, "check_tor_button")
    assert ui.caption_form.values()["temperature"] == 0.61
    assert ui.caption_form.values()["trim_generated_captions"] is True
    opened = []
    class Review(DialogBase):
        def exec(self):
            opened.append(self.session_state)
            return QDialog.DialogCode.Rejected
    monkeypatch.setattr(desktop, "CropReviewDialog", Review)
    ui.recrop_selected_image()
    assert opened[0]["rows"][0]["box"] == [0, 0, 1200, 800]
    assert project.caption_body(1, "description") == caption_before
    assert not ui.test_errors


def test_batch_recrop_reviews_selected_unlocked_drafts_and_preserves_selection(ui, qt_app, tmp_path, monkeypatch):
    project, sources, originals = sources_and_project(tmp_path, 5)
    # Import one original twice with different fit settings. Approvals must
    # follow numbered draft entries, even when the original paths are identical.
    project.import_images([sources[0].path], fit="pad", background="#123456")
    project.import_images([source.path for source in sources], fit="crop", background="#abcdef")
    project.set_caption_locked(3, True)
    ui.set_project(project)
    ui.allow_upscale.setChecked(True)
    for row in (1, 2, 3, 4):
        ui.images.item(row).setSelected(True)
    ui.caption.setPlainText("My current draft wording")
    assert ui.save_caption()
    assert ui.recrop_button.isEnabled() and ui.recrop_button.text() == "Re-Crop Image(s)"
    assert ui.remove_images_button.text() == "Remove Image(s)"
    before = snapshot(project)
    def review(dialog):
        assert [item.text(0) for item in dialog._items] == ["Img-1.png", "Img-2.png", "Img-4.png", "Img-5.png"]
        assert dialog.image_list.headerItem().text(0) == "Draft images"
        for index, (coords, expected_pixel, expected_fit) in enumerate([
            ((0, 0, 1100, 700), "#123456", "Pad to fit"),
            ((400, 100, 1100, 800), "#324678", "Crop to fill"),
        ]):
            dialog.image_list.setCurrentItem(dialog._items[index])
            dialog._set_box(coords)
            dialog.bucket_choice.setCurrentIndex(1 + BUCKETS.index((1024, 1024)))
            dialog._refresh_preview()
            assert expected_fit in dialog.detail.text()
            assert dialog.final_canvas.pixmap.toImage().pixelColor(0, 0).name() == expected_pixel
            dialog.approve_button.click()
        dialog.image_list.setCurrentItem(dialog._items[2])
        dialog.skip_button.click()
        assert [r["status"] for r in dialog.session_state["rows"]] == ["Approved", "Approved", "Skipped", "Pending"]
        assert dialog.import_button.isEnabled()
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(desktop.CropReviewDialog, "exec", review)
    confirmations = []
    def confirm(parent, title, message, buttons, default):
        confirmations.append(message)
        assert "2 draft images" in message and default == QMessageBox.StandardButton.Cancel
        return QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QMessageBox, "question", confirm)
    ui.recrop_button.click()
    wait_until(qt_app, lambda: ui.task is None)
    assert len(confirmations) == 1 and not ui.test_errors
    assert ui.entry_id == 1 and len(ui.images.selectedItems()) == 5
    assert project.entries[0].source_crop_box == [0, 0, 1100, 700]
    assert project.entries[1].source_crop_box == [400, 100, 1100, 800]
    for index, expected in [(1, (18, 52, 86)), (2, (50, 70, 120))]:
        with Image.open(project.image_path(index)) as result:
            assert result.size == (1024, 1024) and result.getpixel((0, 0)) == expected
    for filename, data in before.items():
        if filename.name not in {"project.json", "Img-1.png", "Img-2.png"}:
            assert (project.root / filename).read_bytes() == data
    assert project.entries[2].caption_locked and all(entry.source_crop_box is None for entry in project.entries[2:])
    assert all(path.read_bytes() == data for path, data in originals.items())
    assert DatasetProject.open(project.root).entries == project.entries


def test_cancel_locating_later_missing_original_aborts_batch(ui, qt_app, tmp_path, monkeypatch):
    project, sources, _ = sources_and_project(tmp_path)
    project.import_images([source.path for source in sources])
    ui.set_project(project)
    ui.images.item(1).setSelected(True)
    before = snapshot(project)
    sources[1].path.unlink()
    def locate(parent, title, *args, **kwargs):
        assert "Img-2.png" in title
        return "", ""
    monkeypatch.setattr(desktop.file_dialogs, "get_open_file_name", locate)
    monkeypatch.setattr(desktop, "CropReviewDialog", lambda *args, **kwargs: pytest.fail("review opened after cancellation"))
    ui.recrop_button.click()
    wait_until(qt_app, lambda: ui.task is None)
    assert not ui.test_errors and snapshot(project) == before


def test_batch_recrop_scan_is_responsive_and_cancellable(ui, qt_app, tmp_path, monkeypatch):
    project, sources, _ = sources_and_project(tmp_path, 3)
    project.import_images([source.path for source in sources])
    ui.set_project(project)
    ui.images.selectAll()
    before = snapshot(project)
    entered, release = Event(), Event()
    inspected = []
    scan = project.scan_crop_sources
    def slow_scan(paths):
        inspected.append(tuple(paths))
        assert QThread.currentThread() != qt_app.thread()
        entered.set()
        if not release.wait(3):
            raise TimeoutError("Qt event loop did not continue while originals were scanned")
        return scan(paths)
    monkeypatch.setattr(project, "scan_crop_sources", slow_scan)
    monkeypatch.setattr(desktop, "CropReviewDialog", lambda *a, **kw: pytest.fail("Canceled scan opened a review"))
    timer = QTimer()
    ticks = []
    timer.timeout.connect(lambda: ticks.append(1))
    try:
        ui.recrop_button.click()
        assert ui.task is not None
        wait_until(qt_app, entered.is_set)
        timer.start(5)
        wait_until(qt_app, lambda: len(ticks) >= 3 and "1 / 3" in ui.status.text())
        assert ui.cancel_button.isEnabled()
        ui.cancel_button.click()
    finally:
        timer.stop()
        release.set()
    wait_until(qt_app, lambda: ui.task is None)
    assert len(inspected) == 1 and "canceled" in ui.status.text()
    assert snapshot(project) == before and not ui.test_errors


def test_batch_recrop_relocates_and_checks_changed_sources_on_main_thread(ui, qt_app, tmp_path, monkeypatch):
    project, sources, _ = sources_and_project(tmp_path, 3)
    project.import_approved_crops([ApprovedCrop(source, (100, 0, 1000, 700)) for source in sources])
    ui.set_project(project)
    ui.images.selectAll()
    before = snapshot(project)
    Image.new("RGB", (1199, 801), "red").save(sources[0].path)
    moved = sources[1].path.rename(tmp_path / "relocated.png")
    scan = project.scan_crop_sources
    inspected = []
    def record_scan(paths):
        assert QThread.currentThread() != qt_app.thread()
        inspected.extend(paths)
        return scan(paths)
    monkeypatch.setattr(project, "scan_crop_sources", record_scan)
    def locate(parent, title, *a, **kw):
        assert QThread.currentThread() == qt_app.thread() and "Img-2.png" in title
        return str(moved), ""
    monkeypatch.setattr(desktop.file_dialogs, "get_open_file_name", locate)
    def confirm(parent, title, message, *a):
        assert QThread.currentThread() == qt_app.thread() and "Img-1.png" in message
        return QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QMessageBox, "question", confirm)
    reviewed = []
    class Review(DialogBase):
        def exec(self):
            assert QThread.currentThread() == qt_app.thread()
            reviewed.extend(self.session_state["rows"])
            return QDialog.DialogCode.Rejected
    monkeypatch.setattr(desktop, "CropReviewDialog", Review)
    ui.recrop_button.click()
    wait_until(qt_app, lambda: reviewed and ui.task is None)
    assert [r["box"] for r in reviewed] == [[0, 0, 1199, 801], [0, 0, 1200, 800], [100, 0, 1000, 700]]
    assert inspected == [sources[0].path, sources[2].path, moved]
    assert reviewed[1]["source"]["path"] == str(moved)
    assert snapshot(project) == before and not ui.test_errors


def test_batch_recrop_scan_failure_closes_worker_before_editing(ui, qt_app, tmp_path, monkeypatch):
    project, sources, _ = sources_and_project(tmp_path, 2)
    project.import_images([source.path for source in sources])
    ui.set_project(project)
    ui.images.selectAll()
    before = snapshot(project)
    sources[1].path.write_bytes(b"Unreadable original image")
    monkeypatch.setattr(desktop, "CropReviewDialog", lambda *a, **kw: pytest.fail("Invalid image opened a review"))
    ui.recrop_button.click()
    wait_until(qt_app, lambda: ui.task is None)
    assert len(ui.test_errors) == 1 and sources[1].path.name in ui.test_errors[0]
    assert snapshot(project) == before
