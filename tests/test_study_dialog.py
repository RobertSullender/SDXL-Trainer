"""Study a draft through the Dataset page, including its navigation and autosave."""
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPushButton

from sdxl_trainer import app as desktop
from sdxl_trainer.dataset import DatasetProject
from sdxl_trainer.study_dialog import StudyDatasetDialog
from test_caption_locks import snapshot
from test_strict_caption_ui import structured_project
from test_ui import qt_app, wait_until, window


def test_study_entry_point_and_escape_preserve_the_draft_and_selection(window, qt_app, tmp_path):
    assert not window.study_button.isEnabled()
    window.set_project(DatasetProject.create(tmp_path / "empty"))
    assert not window.study_button.isEnabled()
    project = structured_project(window, tmp_path, 4)
    project.set_caption_locked(1, True)
    window.refresh_images(1)
    window.images.item(2).setSelected(True)
    selected = window.images.selectedIndexes()
    finalize = next(b for b in window.findChildren(QPushButton) if b.text() == "Finalize Dataset")
    assert window.study_button.geometry().right() < finalize.geometry().left()
    assert window.study_button.geometry().center().y() == finalize.geometry().center().y()
    before = snapshot(project)
    mtimes = {p: p.stat().st_mtime_ns for p in project.root.rglob("*") if p.is_file()}

    window.study_button.click()
    dialog = window.findChild(StudyDatasetDialog)
    assert dialog and dialog.isVisible()
    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert window.findChild(StudyDatasetDialog) is None
    assert window.entry_id == 1 and window.images.selectedIndexes() == selected
    assert before == snapshot(project)
    assert all(p.stat().st_mtime_ns == mtime for p, mtime in mtimes.items())


@pytest.mark.parametrize("failed_autosave", [False, True])
def test_study_uses_pending_editor_and_current_training_controls(window, tmp_path, monkeypatch, failed_autosave):
    project = structured_project(window, tmp_path)
    window.training_controls["batch_size"].setValue(4)
    policy = window.training_controls["caption_policy"]
    policy.setCurrentIndex(policy.findData("alternate"))
    window.caption_timer.setInterval(60_000)
    window.caption.setPlainText("Fresh draft in the editor.")
    disk = snapshot(project)
    received = {}
    if failed_autosave:
        def fail(*args):
            raise OSError("Disk full")

        with monkeypatch.context() as patch:
            patch.setattr(project, "save_caption", fail)
            window.caption_timer.timeout.emit()
        assert not window.caption_timer.isActive() and window.test_errors == ["Disk full"]

    class InspectStudy(StudyDatasetDialog):
        def __init__(self, project, batch_size, caption_policy, *, overrides, parent):
            super().__init__(project, batch_size, caption_policy, overrides=overrides, parent=parent)
            received.update(batch=batch_size, policy=caption_policy, edits=overrides)

    monkeypatch.setattr(desktop, "StudyDatasetDialog", InspectStudy)
    window.study_button.click()
    assert received["batch"] == 4 and received["policy"] == "alternate"
    assert received["edits"][1].description == "Fresh draft in the editor."
    assert received["edits"][1].tags == project.caption_body(1, "tags")
    assert window.caption_timer.isActive() == (not failed_autosave)
    assert snapshot(project) == disk
    window.findChild(InspectStudy).reject()


def test_study_drills_into_bucket_and_returns_to_chosen_copy(window, qt_app, tmp_path):
    project = structured_project(window, tmp_path, 3)
    window.images.item(1).setSelected(True)
    before = snapshot(project)
    window.study_button.click()
    dialog = window.findChild(StudyDatasetDialog)
    wait_until(qt_app, lambda: dialog.bucket_table.model().rowCount() > 0)
    assert dialog.tabs.tabText(dialog.tabs.currentIndex()) == "Resolution Buckets"
    dialog.bucket_table.selectRow(0)
    wait_until(qt_app, lambda: dialog.scope_box.currentIndex() > 0)
    dialog.scope_box.setCurrentIndex(0)
    dialog.tabs.setCurrentIndex(2)
    wait_until(qt_app, lambda: dialog.group_table.model().rowCount() == 3)
    dialog.group_table.selectRow(2)
    wait_until(qt_app, lambda: dialog.member_table.model().rowCount() == 1)
    dialog.member_table.selectRow(0)
    wait_until(qt_app, dialog.show_button.isEnabled)
    chosen = dialog.member_table.current_record().id
    dialog.show_button.click()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert window.findChild(StudyDatasetDialog) is None
    assert len(window.images.selectedItems()) == 1
    assert window.entry_id == chosen == window.images.selectedItems()[0].data(Qt.ItemDataRole.UserRole)
    assert before == snapshot(project)


def test_frequency_preview_alternates_sections_and_links_highlights(window, qt_app, tmp_path):
    project = structured_project(window, tmp_path, 2)
    project.save_caption_body(1, "description", "Blue sky and BLUE   SKY.")
    project.save_caption_body(1, "tags", "Blue Sky, landscape")
    project.save_caption_body(2, "tags", "blue skies")
    window.reload_captions()
    before = snapshot(project)
    window.study_button.click()
    dialog = window.findChild(StudyDatasetDialog)
    wait_until(qt_app, lambda: dialog.report is not None)
    dialog.tabs.setCurrentIndex(1)
    dialog.search.setText("  blue sky  ")
    for policy, section, counts in (
        ("both", None, (2, 1)),
        ("alternate", "description", (2, 0)),
        ("alternate", "tags", (0, 1)),
    ):
        dialog.mode_box.setCurrentIndex(dialog.mode_box.findData(policy))
        if section:
            dialog.pass_box.setCurrentIndex(dialog.pass_box.findData(section))
        def hits():
            match = dialog.match_table.current_record()
            return (len(match.description_spans), len(match.tag_spans)) if match else None
        wait_until(qt_app, lambda: hits() == counts)
        frequency = dialog.frequency_table.current_record()
        assert frequency.entries == 1 and frequency.percent == 50.0
        assert (frequency.description, frequency.tags) == counts
        assert dialog.match_table.current_record().row.id == 1
    dialog.reject()
    assert window.training_controls["caption_policy"].currentData() == "description"
    assert before == snapshot(project)
