"""Project-scoped crop workflow checks using disposable sources and Qt dialogs."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys

from PIL import Image
import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QDialog, QMessageBox

from test_ui import attach_ui_counter, qt_app, ui_token_counter, wait_until
from sdxl_trainer import app as desktop
from sdxl_trainer.captioning import CaptionConfig
from sdxl_trainer.crop_sessions import create_session, load_session, save_session, source_from_dict
from sdxl_trainer.dataset import ApprovedCrop, DatasetProject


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
    assert "trim_generated_captions" not in ui.caption_form.values()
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
