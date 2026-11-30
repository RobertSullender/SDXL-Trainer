"""Caption locks protect approved wording across native editing workflows."""
import json
import re
import sys

from PIL import Image
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QComboBox, QDialog, QMessageBox, QPushButton

from test_ui import attach_ui_counter, qt_app, ui_token_counter, wait_until
from sdxl_trainer import app as desktop
from sdxl_trainer.dataset import DatasetProject
from sdxl_trainer.widgets import CaptionEditor


@pytest.fixture
def ui(qt_app, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(desktop, "projects_dir", lambda: tmp_path / "projects")
    monkeypatch.setattr(desktop.Window, "request_token_count", lambda self: None)
    errors, exceptions = [], []
    monkeypatch.setattr(desktop.Window, "error", lambda self, message: errors.append(str(message)))
    monkeypatch.setattr(sys, "excepthook", lambda *args: exceptions.append(args))
    result = desktop.Window()
    attach_ui_counter(result)
    result.test_errors = errors
    result.show(); qt_app.processEvents()
    yield result
    if result.task:
        result.task.cancel.set()
        wait_until(qt_app, lambda: result.task is None)
    result.close(); qt_app.processEvents()
    assert not exceptions, exceptions
    monkeypatch.undo()
    result.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qt_app.processEvents()


def project_with_captions(tmp_path, count=3):
    project = DatasetProject.create(tmp_path / "Draft")
    project.caption_counter = ui_token_counter()
    originals = tmp_path / "originals"; originals.mkdir()
    for index in range(count):
        image = originals / f"Source-{index}.png"
        Image.new("RGB", (1024, 1024), (40 + index * 20, 70, 130)).save(image)
        image.with_suffix(".txt").write_text(f"**Description**\nOriginal caption {index + 1}\n\n**Tags**\nColor", encoding="utf-8")
    project.import_images([originals])
    return project


def caption_bytes(project):
    return {entry.id: (project.image_dir / entry.caption).read_bytes() for entry in project.entries}


def fake_caption_server(monkeypatch):
    calls = []
    class Server:
        def __init__(self, config): pass
        def start(self, cancel): pass
        def stop(self): pass
        def caption(self, image, cancel):
            calls.append(("caption", image.name))
            return f"Generated {image.name}"
        def refine(self, image, current, cancel):
            calls.append(("refine", image.name))
            return f"Refined {image.name}"
    monkeypatch.setattr(desktop, "CaptionServer", Server)
    monkeypatch.setattr(desktop.CaptionConfig, "validate", lambda self: [])
    return calls


def test_lock_saves_pending_caption_before_read_only_and_unlock_restores_typing(ui, qt_app, tmp_path):
    assert not ui.caption_lock.isEnabled()
    project = project_with_captions(tmp_path, 2)
    ui.set_project(project, created=True)
    assert ui.caption_lock.isEnabled() and not ui.caption_lock.isChecked()
    ui.caption.setPlainText("Finished wording, still waiting for autosave.")
    ui.caption_lock.click()
    assert project.caption_body(1, "description") == "Finished wording, still waiting for autosave."
    assert project.entries[0].caption_locked is True
    assert ui.caption_lock.isChecked() and ui.caption.isReadOnly()
    assert "[Locked]" in ui.images.item(0).text()
    assert json.loads((project.root / "project.json").read_text())["entries"][0]["caption_locked"] is True
    before = caption_bytes(project)
    ui.caption.setFocus()
    QTest.keyClicks(ui.caption, " accidental change")
    assert ui.caption.toPlainText() == project.caption_body(1, "description")
    assert ui.save_caption() and caption_bytes(project) == before
    ui.caption_lock.click()
    assert not ui.caption_lock.isChecked() and not ui.caption.isReadOnly()
    assert project.entries[0].caption_locked is False
    ui.caption.moveCursor(desktop.QTextCursor.MoveOperation.End)
    QTest.keyClicks(ui.caption, " Revised.")
    assert ui.save_caption()
    assert project.caption_body(1, "description").endswith(" Revised.")
    assert not ui.test_errors


def test_lock_follows_current_image_and_survives_draft_renumber_and_reopen(ui, qt_app, tmp_path, monkeypatch):
    project = project_with_captions(tmp_path, 2)
    project.set_caption_locked(2, True)
    ui.set_project(project, created=True)
    assert not ui.caption_lock.isChecked() and not ui.caption.isReadOnly()
    ui.images.setCurrentRow(1)
    assert ui.caption_lock.isChecked() and ui.caption.isReadOnly()
    ui.images.setCurrentRow(0)
    assert not ui.caption_lock.isChecked() and not ui.caption.isReadOnly()
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    ui.remove_selected_images()
    wait_until(qt_app, lambda: ui.task is None)
    assert len(project.entries) == 1 and project.entries[0].id == 1
    assert project.entries[0].caption_locked and project.caption_body(1, "description") == "Original caption 2"
    assert ui.caption_lock.isChecked() and ui.caption.isReadOnly()
    restored = DatasetProject.open(project.root)
    ui.set_project(restored)
    assert ui.caption_lock.isChecked() and ui.caption.isReadOnly()
    other = desktop.Window()
    try:
        other.set_project(DatasetProject.open(project.root))
        assert other.caption_lock.isChecked() and other.caption.isReadOnly()
    finally:
        other.close(); qt_app.processEvents()
    assert not ui.test_errors


def test_failed_lock_metadata_save_rolls_back_checkbox_and_keeps_editor_editable(ui, tmp_path, monkeypatch):
    project = project_with_captions(tmp_path, 1)
    ui.set_project(project, created=True)
    ui.caption.setPlainText("Save this wording before locking.")
    def failed_save():
        raise OSError("Simulated project save failure")
    monkeypatch.setattr(project, "save", failed_save)
    ui.caption_lock.click()
    assert not project.entries[0].caption_locked
    assert not ui.caption_lock.isChecked() and not ui.caption.isReadOnly()
    assert project.caption_body(1, "description") == "Save this wording before locking."
    assert ui.test_errors and "failure" in ui.test_errors[-1].lower()


@pytest.mark.parametrize("refine", [False, True])
def test_selected_captioning_and_refinement_skip_locked_captions(ui, qt_app, tmp_path, monkeypatch, refine):
    project = project_with_captions(tmp_path)
    project.save_generated_bodies(1, {"description": "Locked partial source"}, "Description: " + "Earlier context limit")
    project.set_caption_locked(1, True)
    before = (project.image_dir / "Img-1.txt").read_bytes()
    ui.set_project(project, created=True)
    ui.images.selectAll()
    calls = fake_caption_server(monkeypatch)
    confirmations = []
    def confirm(*args):
        confirmations.append(args[2]); return QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QMessageBox, "question", confirm)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)
    ui.auto_caption(False, refine=refine)
    wait_until(qt_app, lambda: ui.task is None)
    action = "refine" if refine else "caption"
    assert calls == [(action, "Img-2.png"), (action, "Img-3.png")]
    assert (project.image_dir / "Img-1.txt").read_bytes() == before
    assert project.entries[0].caption_incomplete_reason == "Description: Earlier context limit"
    assert project.entries[0].caption_locked
    assert project.caption_body(2, "description") == ("Refined Img-2.png" if refine else "Generated Img-2.png")
    if refine:
        assert len(confirmations) == 1 and "2 images" in confirmations[0]
    assert ui.caption.isReadOnly() and ui.caption_lock.isChecked()
    assert not ui.test_errors


@pytest.mark.parametrize(("all_empty", "refine"), [(False, False), (False, True), (True, False)])
def test_all_locked_targets_never_load_model_or_tokenizers(ui, tmp_path, monkeypatch, all_empty, refine):
    project = project_with_captions(tmp_path, 2)
    for entry in project.entries:
        project.set_caption_locked(entry.id, True)
    ui.set_project(project, created=True); ui.images.selectAll()
    before = caption_bytes(project)
    monkeypatch.setattr(desktop, "CaptionServer", lambda *args: pytest.fail("Locked targets must not load a model"))
    monkeypatch.setattr(desktop.QProcess, "start", lambda *args: pytest.fail("Locked targets must not start a tokenizer worker"))
    monkeypatch.setattr(QMessageBox, "question", lambda *args: pytest.fail("Locked targets must not open a confirmation"))
    ui.auto_caption(all_empty, refine=refine)
    assert ui.task is None and caption_bytes(project) == before
    assert "lock" in ui.status.text().lower()
    assert not ui.refine_captions_button.isEnabled()
    assert not ui.clear_captions_button.isEnabled()
    assert not ui.test_errors


def test_caption_all_empty_skips_locked_empty_caption(ui, qt_app, tmp_path, monkeypatch):
    project = project_with_captions(tmp_path)
    project.save_caption_body(2, "description", "")
    project.set_caption_locked(1, True)
    ui.set_project(project, created=True)
    calls = fake_caption_server(monkeypatch)
    ui.auto_caption(True)
    wait_until(qt_app, lambda: ui.task is None)
    assert calls == [("caption", "Img-2.png")]
    assert project.caption_body(1, "description") == "Original caption 1" and project.entries[0].caption_locked
    assert project.caption_body(2, "description") == "Generated Img-2.png"
    assert project.caption_body(3, "description") == "Original caption 3"
    assert not ui.test_errors


def test_clear_selected_counts_only_unlocked_images_and_all_locked_call_is_noop(ui, qt_app, tmp_path, monkeypatch):
    project = project_with_captions(tmp_path, 2)
    project.set_caption_locked(1, True)
    ui.set_project(project, created=True); ui.images.selectAll()
    confirmations = []
    def confirm(*args):
        confirmations.append(args[2]); return QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QMessageBox, "question", confirm)
    ui.clear_selected_captions()
    wait_until(qt_app, lambda: ui.task is None)
    assert len(confirmations) == 1 and re.search(r"\b1\b", confirmations[0])
    assert project.caption_body(1, "description") == "Original caption 1" and project.caption_body(2, "description") == ""
    ui.images.clearSelection()
    ui.images.item(0).setSelected(True)
    assert not ui.clear_captions_button.isEnabled()
    monkeypatch.setattr(QMessageBox, "question", lambda *args: pytest.fail("Unlock before clearing"))
    ui.clear_selected_captions()
    assert ui.task is None and project.caption_body(1, "description") == "Original caption 1"
    assert "lock" in ui.status.text().lower()
    assert not ui.test_errors


def test_bulk_caption_counts_and_changes_only_unlocked_scope(ui, qt_app, tmp_path, monkeypatch):
    project = project_with_captions(tmp_path)
    project.set_caption_locked(1, True)
    ui.set_project(project, created=True)
    ui.images.item(1).setSelected(True)
    ui.caption_workflow.setCurrentIndex(ui.caption_workflow.findData("manual"))
    ui.bulk_operation.setCurrentIndex(ui.bulk_operation.findData("append"))
    ui.bulk_text.setPlainText("New tag")
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    ui.bulk_apply.click()
    wait_until(qt_app, lambda: ui.task is None)
    assert project.caption_body(1, "description") == "Original caption 1"
    assert project.caption_body(2, "description") == "Original caption 2, New tag"
    assert project.caption_body(3, "description") == "Original caption 3"
    assert not ui.test_errors


def test_locked_current_image_blocks_recrop_before_source_or_dialog_work(ui, tmp_path, monkeypatch):
    project = project_with_captions(tmp_path, 1)
    project.set_caption_locked(1, True)
    ui.set_project(project, created=True)
    before = {path.name: path.read_bytes() for path in project.image_dir.iterdir()}
    assert not ui.recrop_button.isEnabled()
    monkeypatch.setattr(project, "scan_crop_sources", lambda *args, **kwargs: pytest.fail("Locked caption blocks source inspection"))
    monkeypatch.setattr(desktop, "CropReviewDialog", lambda *args, **kwargs: pytest.fail("Locked caption blocks re-crop dialog"))
    ui.recrop_selected_image()
    assert ui.task is None and "lock" in ui.status.text().lower()
    assert {path.name: path.read_bytes() for path in project.image_dir.iterdir()} == before
    assert not ui.test_errors


def test_locked_editor_has_no_spelling_replacement_actions(ui, tmp_path, monkeypatch):
    project = project_with_captions(tmp_path, 1)
    project.save_caption_body(1, "description", "mispelled")
    project.set_caption_locked(1, True)
    ui.set_project(project, created=True)
    class Checker:
        available = True
        def check(self, word): return False
        def suggest(self, word): return ["misspelled"]
    ui.caption.checker = Checker()
    class Menu:
        executed = False
        def addMenu(self, title):
            pytest.fail("A locked editor must not offer spelling replacements")
        def exec(self, *args):
            self.executed = True
    menu = Menu()
    monkeypatch.setattr(ui.caption, "createStandardContextMenu", lambda: menu)
    point = ui.caption.cursorRect().center()
    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point, ui.caption.viewport().mapToGlobal(point))
    # Call the editor's override directly: Qt's read-only viewport dispatch can
    # otherwise open its native standard menu inside the offscreen test runner.
    ui.caption.contextMenuEvent(event)
    assert menu.executed
    assert ui.caption.toPlainText() == project.caption_body(1, "description") == "mispelled"
