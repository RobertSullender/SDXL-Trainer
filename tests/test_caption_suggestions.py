"""Dataset-local suggestions and native caption editor interactions."""
import json
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QInputMethodEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from PIL import Image

from sdxl_trainer.dataset import DatasetProject
from test_ui import qt_app, wait_until, window


def draft(path, descriptions, tags):
    project = DatasetProject.create(path / "draft")
    original = path / "image.png"
    Image.new("RGB", (80, 80)).save(original)
    for i, (description, body) in enumerate(zip(descriptions, tags), 1):
        project.import_images([original])
        project.save_caption_body(i, "description", description)
        project.save_caption_body(i, "tags", body)
    return project


def activate(window, editor, qt_app):
    window.activateWindow()
    editor.setFocus()
    qt_app.processEvents()
    assert editor.hasFocus()


def test_tab_accepts_project_tags_and_complete_phrases_in_both_editors(window, qt_app, tmp_path):
    project = draft(tmp_path, ["Morning light, a red bicycle waits.", "The road is quiet.", ""],
                    ["Warm Light, Wide Lens", "Warm Light, Wide Angle", ""])
    window.set_project(project)
    project.set_caption_locked(1, True)
    window.images.setCurrentRow(2)
    wait_until(qt_app, lambda: window.caption_suggestions._scan is None)
    editor = window.caption
    activate(window, editor, qt_app)
    QTest.keyClicks(editor, "Morning l")
    assert editor.popup.isVisible()
    QTest.keyClick(editor, Qt.Key.Key_Tab)
    assert editor.toPlainText() == "Morning light"
    assert not editor.popup.isVisible()

    # Complete a tag inside a Description, with other words before the prefix.
    QTest.keyClicks(editor, " with war")
    QTest.keyClick(editor, Qt.Key.Key_Tab)
    assert editor.toPlainText() == "Morning light with Warm Light"
    editor.undo()
    assert editor.toPlainText() == "Morning light with war"
    QTest.keyClicks(editor, "m")
    QTest.keyClick(editor, Qt.Key.Key_Escape)
    assert not editor.popup.isVisible() and editor.toPlainText().endswith("warm")

    window.caption_view.setCurrentIndex(1)
    editor = window.tags_caption
    activate(window, editor, qt_app)
    QTest.keyClicks(editor, "wi")
    assert editor.popup.isVisible() and editor.popup.model().index(0, 0).data() == "Wide Angle"
    QTest.keyClick(editor, Qt.Key.Key_Down, Qt.KeyboardModifier.AltModifier)
    QTest.keyClick(editor, Qt.Key.Key_Tab)
    assert editor.toPlainText() == "Wide Lens"
    assert project.caption_body(1, "tags") == "Warm Light, Wide Lens"


def test_completions_preserve_unicode_cursor_surroundings_and_only_change_manual_input(window, qt_app, tmp_path):
    project = draft(tmp_path, ["A quiet village.", ""], ["Blue House, Café Terrace", ""])
    window.set_project(project)
    wait_until(qt_app, lambda: window.caption_suggestions._scan is None)
    window.images.setCurrentRow(1)
    window.caption_workflow.setCurrentIndex(window.caption_workflow.findData("manual"))
    window.caption_view.setCurrentIndex(1)
    editor = window.bulk_text
    activate(window, editor, qt_app)
    editor.setPlainText("😀, \n🟢,  , next")
    cursor = editor.textCursor()
    cursor.setPosition(len("😀, \n🟢,  ".encode("utf-16-le")) // 2)
    editor.setTextCursor(cursor)
    QTest.keyClicks(editor, "caf")
    commit = QInputMethodEvent()
    commit.setCommitString("é")
    QApplication.sendEvent(editor, commit)
    assert editor.popup.isVisible()
    QTest.keyClick(editor, Qt.Key.Key_Tab)
    assert editor.toPlainText() == "😀, \n🟢,  Café Terrace, next"
    assert window.tags_caption.toPlainText() == ""
    QTest.keyClick(editor, Qt.Key.Key_Backspace)
    assert editor.toPlainText() == "😀, \n🟢,  Café Terrac, next"
    QTest.keyClick(editor, Qt.Key.Key_Escape)
    QTest.keyClick(editor, Qt.Key.Key_Tab)
    qt_app.processEvents()
    assert not editor.hasFocus()
    assert not project.caption_body(2, "tags")


def test_project_closures_switches_and_renumbering_refresh_suggestions(window, qt_app, tmp_path):
    project = draft(tmp_path / "first", ["A city.", ""], ["Blue Umbrella", ""])
    window.set_project(project)
    wait_until(qt_app, lambda: window.caption_suggestions._scan is None)
    assert window.caption_suggestions.complete("Blue U")[1] == ["Blue Umbrella"]
    window.images.setCurrentRow(0)
    window.tags_caption.setPlainText("Yellow umbrella")
    assert window.save_caption()
    assert not window.caption_suggestions.complete("Blue U")[1]
    assert window.caption_suggestions.complete("Yellow u")[1] == ["Yellow umbrella"]
    # Bulk/generation reload should reread saved fields.
    project.save_caption_body(1, "tags", "Orange umbrella")
    window.reload_captions()
    wait_until(qt_app, lambda: window.caption_suggestions._scan is None)
    assert not window.caption_suggestions.complete("Yellow u")[1]
    assert window.caption_suggestions.complete("Orange u")[1] == ["Orange umbrella"]
    empty = draft(tmp_path / "second", [""], [""])
    window.set_project(empty)
    assert window.caption_suggestions.complete("Orange u")[1] == []
    wait_until(qt_app, lambda: window.caption_suggestions._scan is None)
    assert window.caption_suggestions.complete("Orange u")[1] == []


def test_completion_at_cursor_reuses_existing_period_and_leaves_next_sentence(window, qt_app, tmp_path):
    project = draft(tmp_path, ["A quiet village.", ""], ["✨, Dr. Example", ""])
    window.set_project(project)
    window.images.setCurrentRow(1)
    wait_until(qt_app, lambda: window.caption_suggestions._scan is None)
    assert window.caption_suggestions.complete("✨")[1] == ["✨"]
    assert window.caption_suggestions.complete("Dr. E") == ("E", ["Example"])
    editor = window.caption
    activate(window, editor, qt_app)
    editor.setPlainText("😀.  A quiet . Next detail.")
    cursor = editor.textCursor()
    cursor.setPosition(len("😀.  A quiet ".encode("utf-16-le")) // 2)
    editor.setTextCursor(cursor)
    QTest.keyClicks(editor, "v")
    QTest.keyClick(editor, Qt.Key.Key_Tab)
    assert editor.toPlainText() == "😀.  A quiet village. Next detail."


def test_renumbered_images_drop_removed_suggestions_and_popups(window, qt_app, tmp_path):
    from sdxl_trainer.project_remove import remove_images
    project = draft(tmp_path, ["Two shapes.", "A square."], ["Amber Circle", "Blue Square"])
    window.set_project(project)
    wait_until(qt_app, lambda: window.caption_suggestions._scan is None)
    window.images.setCurrentRow(1)
    editor = window.caption
    activate(window, editor, qt_app)
    editor.selectAll()
    QTest.keyClicks(editor, "Am")
    assert editor.popup.isVisible()
    remove_images(project, [1])
    window.entry_id = None
    window.refresh_images(1)
    wait_until(qt_app, lambda: window.caption_suggestions._scan is None)
    assert not editor.popup.isVisible()
    assert window.caption_suggestions.complete("Am")[1] == []
    assert window.caption_suggestions.complete("Blue S")[1] == ["Blue Square"]


def test_old_background_scan_cannot_publish_into_a_new_project(window, qt_app, tmp_path, monkeypatch):
    from threading import Event, current_thread, main_thread
    project = draft(tmp_path / "old", ["A cloud.", "Another cloud."], ["Old value", "Obsolete value"])
    new = draft(tmp_path / "new", ["Something new."], ["New value"])
    read = project.caption_document_for_entry
    started, resume, returned = Event(), Event(), Event()
    def delayed(entry):
        if current_thread() is not main_thread():
            started.set()
            assert resume.wait(3)
            returned.set()
        return read(entry)
    monkeypatch.setattr(project, "caption_document_for_entry", delayed)
    window.set_project(project)
    try:
        wait_until(qt_app, started.is_set)
        window.set_project(new)
    finally:
        resume.set()
    wait_until(qt_app, lambda: returned.is_set() and window.caption_suggestions._scan is None)
    assert not window.caption_suggestions.complete("Old v")[1]
    assert window.caption_suggestions.complete("New v")[1] == ["New value"]


@pytest.mark.parametrize("separator", [",", ".", "，", "。"])
def test_completion_keeps_adjacent_tags_and_their_counts(window, qt_app, tmp_path, separator):
    project = draft(tmp_path, ["Previous tag, Glass light, 1 dog.", ""],
                    ["Glass light. 1 dog", ""])
    window.set_project(project)
    window.images.setCurrentRow(1)
    wait_until(qt_app, lambda: window.caption_suggestions._scan is None)
    window.caption_view.setCurrentIndex(1)
    editor = window.tags_caption
    activate(window, editor, qt_app)
    before = "😀. PREVIOUS TAG" + separator + "  "
    after = separator + " 1 woman, 1 scarf."
    editor.setPlainText(before + "xture" + after)
    cursor = editor.textCursor()
    cursor.setPosition(len(before.encode("utf-16-le")) // 2)
    editor.setTextCursor(cursor)
    QTest.keyClicks(editor, "Glass li")
    assert editor.popup.isVisible()
    assert editor.popup.currentIndex().data() == "Glass light"
    QTest.keyClick(editor, Qt.Key.Key_Tab)
    assert editor.toPlainText() == before + "Glass light" + after
    editor.undo()
    assert editor.toPlainText() == before + "Glass lixture" + after


@pytest.mark.parametrize("section", [0, 1])
def test_plain_arrows_navigate_wrapped_lines_while_suggestions_are_open(window, qt_app, tmp_path, section):
    project = draft(tmp_path, ["Another sentence.", ""], ["Amber circle, Amber square", ""])
    window.set_project(project)
    window.images.setCurrentRow(1)
    wait_until(qt_app, lambda: window.caption_suggestions._scan is None)
    window.caption_view.setCurrentIndex(section)
    editor = window.caption_tabs.currentWidget()
    editor.setFixedWidth(255)
    activate(window, editor, qt_app)
    before = "An ordinary sentence that wraps onto several lines. " * 2
    after = ". More words fill several more visible lines in this same paragraph."
    editor.setPlainText(before + after)
    cursor = editor.textCursor()
    cursor.setPosition(len(before))
    editor.setTextCursor(cursor)
    QTest.keyClicks(editor, "Am")
    assert editor.popup.isVisible()
    origin = editor.textCursor().position()
    assert editor.document().firstBlock().layout().lineCount() >= 3
    QTest.keyClick(editor, Qt.Key.Key_Up)
    assert editor.textCursor().position() < origin and not editor.popup.isVisible()
    cursor.setPosition(origin)
    editor.setTextCursor(cursor)
    QTest.keyClicks(editor, "b")
    assert editor.popup.isVisible()
    QTest.keyClick(editor, Qt.Key.Key_Down)
    assert editor.textCursor().position() > origin + 1 and not editor.popup.isVisible()
    assert editor.toPlainText() == before + "Amb" + after


def test_typing_suggestions_switch_dismisses_and_persists_across_reopen(window, qt_app, tmp_path):
    from sdxl_trainer.app import Window
    from sdxl_trainer.paths import config_dir

    project = draft(tmp_path, ["A cat.", ""], ["Amber circle", ""])
    window.set_project(project)
    window.images.setCurrentRow(1)
    wait_until(qt_app, lambda: window.caption_suggestions._scan is None)
    activate(window, window.caption, qt_app)
    QTest.keyClicks(window.caption, "Am")
    assert window.typing_suggestions.isChecked() and window.caption.popup.isVisible()
    window.typing_suggestions.setChecked(False)
    assert not window.caption.popup.isVisible()
    assert not window.caption_suggestions.complete("Am")[1]
    assert json.loads((config_dir() / "settings.json").read_text())["typing_suggestions"] is False
    QTest.keyClicks(window.caption, "b")
    assert not window.caption.popup.isVisible()
    second = Window()
    try:
        assert not second.typing_suggestions.isChecked()
        assert not second.caption_suggestions.enabled and second.caption_suggestions._scan is None
    finally:
        second.close()
        second.deleteLater()
    window.typing_suggestions.setChecked(True)
    wait_until(qt_app, lambda: window.caption_suggestions._scan is None)
    activate(window, window.caption, qt_app)
    QTest.keyClicks(window.caption, "e")
    assert window.caption.popup.isVisible()
