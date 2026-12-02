"""Selection-scoped trim, lock and native Dataset keyboard actions."""
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox

from sdxl_trainer import dataset
from sdxl_trainer.dataset import DatasetProject
from test_caption_locks import make_project, snapshot
from test_strict_caption_ui import structured_project
from test_ui import qt_app, wait_until, window


@pytest.mark.parametrize("navigation", ["click", "set_current"])
def test_failed_caption_save_keeps_current_editor_and_selection_until_retry(
        window, qt_app, tmp_path, monkeypatch, navigation):
    project = structured_project(window, tmp_path, 3)
    window.images.item(1).setSelected(True)
    window.caption.setPlainText("Unsaved description")
    window.caption_tabs.setCurrentIndex(1)
    window.tags_caption.setPlainText("Unsaved tags")
    old = project.caption_text(1)

    def go_to_third():
        if navigation == "click":
            pos = window.images.visualItemRect(window.images.item(2)).center()
            QTest.mouseClick(window.images.viewport(), Qt.MouseButton.LeftButton, pos=pos)
        else:
            window.images.setCurrentRow(2)
        qt_app.processEvents()

    def fail(*args):
        raise OSError("Disk full")

    with monkeypatch.context() as patch:
        patch.setattr(project, "save_caption", fail)
        go_to_third()
        assert window.images.currentRow() == 0 and window.entry_id == 1
        assert {i.row() for i in window.images.selectedIndexes()} == {0, 1}
        assert window.caption.toPlainText() == "Unsaved description"
        assert window.tags_caption.toPlainText() == "Unsaved tags"
        assert project.caption_text(1) == old and window.test_errors == ["Disk full"]
    go_to_third()
    assert window.entry_id == 3 and window.images.currentRow() == 2
    assert project.caption_body(1, "description") == "Unsaved description"
    assert project.caption_body(1, "tags") == "Unsaved tags"


def test_jobs_wait_for_pending_edits_to_be_saved(window, qt_app, tmp_path, monkeypatch):
    project = structured_project(window, tmp_path)
    window.caption.setPlainText("Describe the image.")
    started = []

    def fail(*args):
        raise OSError("Disk full")

    def job(task):
        started.append(project.caption_body(1, "description"))

    with monkeypatch.context() as patch:
        patch.setattr(project, "save_caption", fail)
        window.run_task("Testing", job)
        assert window.task is None and not started
        assert window.caption.toPlainText() == "Describe the image." and window.test_errors == ["Disk full"]
    window.run_task("Testing", job)
    wait_until(qt_app, lambda: window.task is None)
    assert started == ["Describe the image."]


def test_leaving_an_unedited_caption_preserves_external_changes(window, tmp_path):
    project = structured_project(window, tmp_path)
    project.save_caption_body(1, "tags", "updated externally")
    window.images.setCurrentRow(1)
    window.images.setCurrentRow(0)
    assert window.tags_caption.toPlainText() == "updated externally"


def test_ctrl_t_trims_both_selected_fields_skips_locks_and_preserves_warnings(window, qt_app, tmp_path):
    project = structured_project(window, tmp_path, 4)
    project.set_caption_locked(2, True)
    for i in (3, 4):
        project.save_generated_bodies(i, {"tags": "blue " * 90}, "Tags: Context full")
    window.refresh_images(1)
    window.images.item(1).setSelected(True)
    window.images.item(2).setSelected(True)
    window.caption.setPlainText("amber " * 100)
    window.tags_caption.setPlainText("round " * 85)
    untouched = {i: project.caption_text(i) for i in (2, 4)}
    window.activateWindow()
    window.caption.setFocus()
    qt_app.processEvents()
    QTest.keyClick(window.caption, Qt.Key.Key_T, Qt.KeyboardModifier.ControlModifier)
    wait_until(qt_app, lambda: window.task is None)
    assert window.status.text() == "Trimmed 2 caption pairs."
    assert window.caption.toPlainText().split() == ["amber"] * 75
    assert window.tags_caption.toPlainText().split() == ["round"] * 75
    assert project.caption_body(3, "tags").split() == ["blue"] * 75
    assert project.entries[2].caption_incomplete_reason == "Tags: Context full"
    assert {i: project.caption_text(i) for i in (2, 4)} == untouched
    assert [entry.caption_locked for entry in project.entries] == [False, True, False, False]
    assert len(window.images.selectedItems()) == 3
    assert window.trim_button.text() == "Trim:Description/Tags"
    assert window.test_errors == []


@pytest.mark.parametrize("size", [(1320, 900), (720, 520)])
@pytest.mark.parametrize("mode", ["generate", "manual"])
def test_dataset_toggles_align_above_both_caption_fields(window, qt_app, size, mode):
    window.resize(*size)
    window.caption_workflow.setCurrentIndex(window.caption_workflow.findData(mode))
    assert window.typing_suggestions.text() == "Typing Suggestions"
    for tab in range(window.caption_view.count()):
        window.caption_view.setCurrentIndex(tab)
        qt_app.processEvents()
        widgets = (window.typing_suggestions, window.caption_lock, window.caption_tabs.currentWidget(), window.trim_button)
        assert all(widget.isVisible() for widget in widgets)
        suggestions, lock, field, trim = (
            widget.rect().translated(widget.mapTo(window, QPoint())) for widget in widgets
        )
        assert abs(suggestions.center().y() - lock.center().y()) <= 1
        assert suggestions.right() < lock.left()
        assert max(suggestions.bottom(), lock.bottom()) < field.top()
        assert field.bottom() < trim.top()
        assert lock.right() == trim.right() == field.right()


def test_batch_lock_cancel_approval_partial_checkbox_and_explicit_unlock(window, qt_app, tmp_path, monkeypatch):
    project = structured_project(window, tmp_path, 4)
    project.set_caption_locked(2, True)
    project.save_caption_body(3, "tags", "red " * 90)
    window.refresh_images(1)
    window.images.item(1).setSelected(True)
    window.images.item(2).setSelected(True)
    assert window.caption_lock.checkState() == Qt.CheckState.PartiallyChecked
    window.activateWindow()
    window.caption.setFocus()
    qt_app.processEvents()
    dialogs = []
    answers = iter([QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Yes])

    def choose(*args):
        dialogs.append(args)
        return next(answers)

    monkeypatch.setattr(QMessageBox, "question", choose)
    original = snapshot(project)
    QTest.keyClick(window.caption, Qt.Key.Key_L, Qt.KeyboardModifier.ControlModifier)
    wait_until(qt_app, lambda: len(dialogs) == 1 and window.task is None)
    assert snapshot(project) == original
    assert window.caption_lock.checkState() == Qt.CheckState.PartiallyChecked
    assert "Img-3.png" in dialogs[0][2] and "Tags" in dialogs[0][2]
    assert dialogs[0][4] == QMessageBox.StandardButton.Cancel
    window.caption_lock.click()
    wait_until(qt_app, lambda: len(dialogs) == 2 and window.task is None)
    assert window.caption_lock.checkState() == Qt.CheckState.Checked and window.caption.isReadOnly()
    assert [entry.caption_locked for entry in DatasetProject.open(project.root).entries] == [True, True, True, False]
    assert project.caption_body(3, "tags").split() == ["red"] * 75
    assert all("[Locked]" in window.images.item(i).text() for i in (0, 1, 2))
    QTest.keyClick(window.images, Qt.Key.Key_U, Qt.KeyboardModifier.ControlModifier)
    wait_until(qt_app, lambda: window.task is None)
    assert all(not entry.caption_locked for entry in DatasetProject.open(project.root).entries)
    assert not window.caption_lock.isChecked() and not window.caption.isReadOnly()
    assert window.caption.hasFocus() and not window.test_errors


def test_batch_lock_incomplete_selection_is_atomic(window, qt_app, tmp_path):
    project = structured_project(window, tmp_path, 3)
    project.save_caption_body(2, "tags", "")
    window.images.item(1).setSelected(True)
    before = snapshot(project)
    window.caption_lock.click()
    wait_until(qt_app, lambda: window.task is None)
    assert window.test_errors and "Img-2.png" in window.test_errors[-1]
    assert snapshot(project) == before
    assert not window.caption_lock.isChecked()


def test_section_shortcuts_focus_corresponding_editor_only_on_dataset(window, qt_app, tmp_path):
    project = structured_project(window, tmp_path, 2)
    window.activateWindow()
    window.navigation.setFocus()
    qt_app.processEvents()
    QTest.keyClick(window.navigation, Qt.Key.Key_T, Qt.KeyboardModifier.AltModifier)
    assert window.active_section() == "tags" and window.tags_caption.hasFocus()
    QTest.keyClick(window.tags_caption, Qt.Key.Key_D, Qt.KeyboardModifier.AltModifier)
    assert window.active_section() == "description" and window.caption.hasFocus()
    window.navigation.setCurrentRow(1)
    window.navigation.setFocus()
    QTest.keyClick(window.navigation, Qt.Key.Key_T, Qt.KeyboardModifier.AltModifier)
    QTest.keyClick(window.navigation, Qt.Key.Key_L, Qt.KeyboardModifier.ControlModifier)
    assert window.pages.currentIndex() == 1 and window.active_section() == "description"
    assert not project.entries[0].caption_locked


@pytest.mark.parametrize("operation", ["trim", "lock"])
def test_failed_second_caption_replace_restores_the_entire_batch(tmp_path, monkeypatch, operation):
    project, _ = make_project(tmp_path, 2)
    for entry in project.entries:
        project.save_generated_bodies(entry.id, {"description": "long " * 90, "tags": "blue"}, "Review")
    original = snapshot(project)
    replace = dataset.os.replace

    def fail_second(source, destination):
        if Path(source).name == "new-Img-2.txt" and Path(destination) == project.image_dir / "Img-2.txt":
            raise OSError("failed second caption")
        return replace(source, destination)

    monkeypatch.setattr(dataset.os, "replace", fail_second)
    with pytest.raises(OSError, match="failed second caption"):
        if operation == "trim":
            project.trim_captions([1, 2])
        else:
            project.set_captions_locked([1, 2], True, approve_trim=True)
    assert snapshot(project) == original
    assert all(not entry.caption_locked for entry in project.entries)


def test_single_remaining_selection_can_lock_when_current_image_is_deselected(window, tmp_path):
    project = structured_project(window, tmp_path)
    window.tags_caption.clear()
    window.images.item(1).setSelected(True)
    window.images.item(0).setSelected(False)
    assert window.images.currentRow() == 0
    assert window.caption_lock.isEnabled()
    window.caption_lock.click()
    assert not project.entries[0].caption_locked and project.entries[1].caption_locked
    assert len(window.images.selectedItems()) == 1 and not window.tags_caption.isReadOnly()


def test_trim_leaves_short_source_bytes_and_requires_an_explicit_selection(tmp_path):
    project, _ = make_project(tmp_path, 1)
    caption = project.image_dir / "Img-1.txt"
    original = b"**Description**\nBlue   \n\n**Tags**\n\n"
    caption.write_bytes(original)
    assert project.trim_captions([1]) == 0 and caption.read_bytes() == original
    for edit in (project.trim_captions, lambda ids: project.set_captions_locked(ids, False)):
        with pytest.raises(TypeError):
            edit(None)
