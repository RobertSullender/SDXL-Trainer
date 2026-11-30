"""Native structured caption workflows with exact fixture tokenization and no model weights."""
import json

from PIL import Image
from PySide6.QtCore import QMimeData, Qt
from PySide6.QtGui import QInputMethodEvent, QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QInputDialog, QMessageBox
import pytest

from sdxl_trainer import app as desktop
from sdxl_trainer.captioning import CaptionError
from sdxl_trainer.caption_policy import LABELS
from sdxl_trainer.dataset import DatasetProject, verify_finalized
from test_ui import REAL_REQUEST_TOKEN_COUNT, fake_token_python, imported_project, qt_app, wait_until, window


def structured_project(window, tmp_path, count=2):
    project, _ = imported_project(tmp_path, count)
    project.caption_counter = window.local_counter
    for entry in project.entries:
        project.save_generated_bodies(entry.id, {
            "description": f"Description for image {entry.id}.",
            "tags": f"Image {entry.id}, Blue",
        })
    window.set_project(project)
    return project


def choose(combo, value):
    index = combo.findData(value)
    assert index >= 0
    combo.setCurrentIndex(index)


@pytest.mark.parametrize("folder", [False, True], ids=["files", "folder"])
@pytest.mark.parametrize("review", [False, True], ids=["automatic", "review"])
def test_picker_imports_valid_and_malformed_pairs_together(window, qt_app, tmp_path, monkeypatch, folder, review):
    project = DatasetProject.create(tmp_path / "draft")
    window.set_project(project, created=True)
    originals = tmp_path / "sources"
    originals.mkdir()
    valid, bad = originals / "a.png", originals / "b.png"
    for path, color in ((valid, "orange"), (bad, "blue")):
        Image.new("RGB", (1024, 1024), color).save(path)
    valid.with_suffix(".txt").write_text("**Description**\n" + "detail " * 90 + "\n**Tags**\nOrange")
    bad.with_suffix(".txt").write_bytes(b"\xffA non-UTF-8 source caption")
    original_bytes = {path: path.read_bytes() for path in originals.iterdir()}
    if folder:
        monkeypatch.setattr(desktop.file_dialogs, "get_existing_directory", lambda *a, **kw: str(originals))
    else:
        monkeypatch.setattr(desktop.file_dialogs, "get_open_file_names", lambda *a, **kw: ([str(valid), str(bad)], ""))
    reviews = []

    class Review:
        def __init__(self, *args, session_state, **kwargs):
            self.session_state = session_state

        def exec(self):
            reviews.append(len(self.session_state["rows"]))
            for row in self.session_state["rows"]:
                row["status"] = "Approved"
            return QDialog.DialogCode.Accepted

        def deleteLater(self):
            pass

    monkeypatch.setattr(desktop, "CropReviewDialog", Review)
    assert window.review_crops.isChecked()
    window.review_crops.setChecked(review)
    window.import_images(folder)
    wait_until(qt_app, lambda: len(project.entries) == 2 and window.task is None)
    assert reviews == ([2] if review else [])
    assert len(project.caption_body(1, "description").split()) == 75
    assert project.caption_body(1, "tags") == "Orange"
    assert project.caption_body(2, "description") == project.caption_body(2, "tags") == ""
    assert window.status.text() == "Imported 2 images." and not window.test_errors
    assert all(path.read_bytes() == original for path, original in original_bytes.items())


def test_fresh_project_prompt_presets_match_their_reset_defaults(window, tmp_path):
    from sdxl_trainer.project_prompts import default_prompt_presets, PROMPT_KEYS
    project = DatasetProject.create(tmp_path / "fresh-defaults")
    window.set_project(project, created=True)
    expected = default_prompt_presets()
    assert window._prompt_presets == expected
    for preset in expected:
        choose(window.prompt_preset, preset)
        assert {key: window.caption_form.controls[key].toPlainText() for key in PROMPT_KEYS} == expected[preset]


def test_pasting_sectioned_text_into_one_body_is_rejected_without_saving_a_partial_heading(window, tmp_path):
    project = structured_project(window, tmp_path)
    before = window.caption.toPlainText()
    mime = QMimeData()
    mime.setText("**Description**\n" + "blue " * 100 + "\n**Tags**\nBlue")
    window.caption.insertFromMimeData(mime)
    assert window.caption.toPlainText() == before
    assert window.save_caption()
    assert project.caption_document(1).description == before


def test_unknown_bold_heading_cannot_make_a_structured_body_fail_its_own_round_trip(window, tmp_path):
    project = structured_project(window, tmp_path)
    before = window.caption.toPlainText()
    window.caption.setPlainText("**Other section**")
    assert window.caption.toPlainText() == before
    assert window.save_caption()
    assert project.caption_document(1).description == before


def test_model_change_saves_pending_caption_before_invalidating_counter(window, tmp_path):
    project, _ = imported_project(tmp_path, 1)
    window.set_project(project)
    window.caption.setPlainText("Pending valid caption before a model change.")
    assert window.caption_timer.isActive()
    window.model_changed()
    assert project.caption_body(1, "description") == "Pending valid caption before a model change."


def test_malformed_selected_caption_cannot_show_or_save_previous_images_text(window, tmp_path):
    project = structured_project(window, tmp_path)
    bad = "**Description**\nOne.\n**Description**\nTwo.\n**Tags**\nBlue"
    path = project.image_path(2).with_suffix(".txt")
    path.write_text(bad)
    window.images.setCurrentRow(1)
    assert window.caption.toPlainText() == window.tags_caption.toPlainText() == ""
    assert window.caption.isReadOnly() and window.tags_caption.isReadOnly()
    assert window.save_caption()
    assert path.read_text() == bad
    assert any("format needs correction" in message for message in window.test_errors)
    window.test_errors.clear()


def test_structured_draft_is_independent_of_the_four_training_choices(window, tmp_path):
    project = structured_project(window, tmp_path)
    choices = window.training_controls["caption_policy"]
    assert [choices.itemData(i) for i in range(choices.count())] == ["description", "tags", "alternate", "both"]
    assert not hasattr(window, "caption_policy")
    assert "trim_generated_captions" not in window.caption_form.controls
    assert "generated_caption_placement" not in window.caption_form.controls
    before = [project.caption_text(entry.id) for entry in project.entries]
    for policy in LABELS:
        choose(choices, policy)
        assert window.training_config().caption_policy == policy
        assert [project.caption_text(entry.id) for entry in project.entries] == before
    window.training_controls["mode"].setCurrentText("full")
    assert window.training_config().caption_policy == "both"
    window.fast_training_button.click()
    assert window.training_config().caption_policy == "both"


def test_visible_section_editors_save_only_their_bodies_and_count_both(window, qt_app, tmp_path):
    project = structured_project(window, tmp_path, count=1)
    window.caption.setPlainText("A precise description.")
    window.tags_caption.setPlainText("Blue, Square, Studio")
    assert window.save_caption()
    assert project.caption_body(1, "description") == "A precise description."
    assert project.caption_body(1, "tags") == "Blue, Square, Studio"
    text = project.caption_text(1)
    assert text.count("**Description**") == text.count("**Tags**") == 1
    window.request_token_count()
    assert "Description" in window.tokens_label.text() and "CLIP-L 5/77" in window.tokens_label.text()
    window.caption_tabs.setCurrentIndex(1)
    assert "Tags" in window.tokens_label.text() and "CLIP-G 5/77" in window.tokens_label.text()
    window.set_project(DatasetProject.open(project.root))
    assert window.caption.toPlainText() == "A precise description."
    assert window.tags_caption.toPlainText() == "Blue, Square, Studio"


def test_editor_rejects_overflow_typing_but_allows_replacement_undo_and_spelling(window, qt_app, tmp_path):
    project, _ = imported_project(tmp_path, 1)
    window.set_project(project)
    editor = window.caption
    full = " ".join(["word"] * 75)
    editor.load_caption(full)
    editor.moveCursor(QTextCursor.MoveOperation.End)
    QTest.keyClicks(editor, " extra")
    assert editor.toPlainText().strip() == full
    assert window.local_counter.count(editor.toPlainText()).valid
    cursor = editor.textCursor()
    cursor.select(QTextCursor.SelectionType.Document)
    editor.setTextCursor(cursor)
    QTest.keyClicks(editor, "replacement")
    assert editor.toPlainText() == "replacement"
    editor.undo()
    assert window.local_counter.count(editor.toPlainText()).valid
    editor.load_caption("word")
    cursor = editor.textCursor()
    cursor.select(QTextCursor.SelectionType.Document)
    editor._replace_spelling(cursor, "spelling correction")
    assert editor.toPlainText() == "spelling correction"
    assert window.save_caption()
    assert project.caption_body(1, "description") == "spelling correction"


def test_editor_paste_ime_and_model_marker_guards(window, qt_app, tmp_path):
    project, _ = imported_project(tmp_path, 1)
    window.set_project(project)
    editor = window.caption
    data = QMimeData()
    data.setText("word " * 120)
    notices = []
    editor.limit_notice.connect(notices.append)
    editor.insertFromMimeData(data)
    assert not notices
    assert window.local_counter.count(editor.toPlainText()).valid
    assert len(editor.toPlainText().split()) == 75
    before = editor.toPlainText()
    editor.moveCursor(QTextCursor.MoveOperation.End)
    event = QInputMethodEvent()
    event.setCommitString(" anotherword")
    qt_app.sendEvent(editor, event)
    assert editor.toPlainText() == before
    data.setText("<|endoftext|>")
    editor.insertFromMimeData(data)
    assert editor.toPlainText() == before
    assert window.save_caption()
    assert window.local_counter.count(project.caption_body(1, "description")).valid


def test_rejected_spelling_edit_keeps_native_undo_redo_valid(window, qt_app, tmp_path):
    project, _ = imported_project(tmp_path, 1)
    window.set_project(project)
    editor = window.caption
    full = " ".join(["word"] * 75)
    editor.load_caption(full)
    cursor = editor.textCursor()
    cursor.setPosition(0)
    cursor.select(QTextCursor.SelectionType.WordUnderCursor)
    editor._replace_spelling(cursor, "two words")
    assert editor.toPlainText() == full
    cursor = editor.textCursor()
    cursor.setPosition(0)
    cursor.select(QTextCursor.SelectionType.WordUnderCursor)
    editor._replace_spelling(cursor, "replacement")
    accepted = editor.toPlainText()
    assert accepted.startswith("replacement ") and window.local_counter.count(accepted).valid
    editor.undo()
    assert editor.toPlainText() == full
    editor.redo()
    assert editor.toPlainText() == accepted
    assert window.local_counter.count(editor.toPlainText()).valid


def test_tokenizer_unavailable_and_pair_lock_disable_both_editors(window, tmp_path):
    project = structured_project(window, tmp_path, count=1)
    window.caption_lock.click()
    assert project.entries[0].caption_locked
    assert window.caption.isReadOnly() and window.tags_caption.isReadOnly()
    window.caption_lock.click()
    assert not window.caption.isReadOnly() and not window.tags_caption.isReadOnly()
    window.local_counter = None
    window.sync_caption_lock()
    assert window.caption.isReadOnly() and window.tags_caption.isReadOnly()


def test_prompt_presets_round_trip_and_reset_without_changing_other_presets(window, qt_app, tmp_path):
    project = structured_project(window, tmp_path, count=1)
    choose(window.prompt_preset, "description")
    window.caption_form.controls["system_prompt"].setPlainText("Description experiment.")
    choose(window.prompt_preset, "tags")
    window.caption_form.controls["system_prompt"].setPlainText("Tags experiment.")
    window.caption_form.controls["refine_user_prompt"].setPlainText("Keep these tag names.")
    assert window.save_caption_settings()
    saved = json.loads((project.root / "caption-prompts.json").read_text())
    assert saved["prompt_presets"]["description"]["system_prompt"] == "Description experiment."
    assert saved["prompt_presets"]["tags"]["system_prompt"] == "Tags experiment."
    window.reset_project_prompt("system_prompt")
    assert window._prompt_presets["description"]["system_prompt"] == "Description experiment."
    assert window.save_caption_settings()
    window.set_project(DatasetProject.open(project.root))
    choose(window.prompt_preset, "tags")
    assert window.caption_form.controls["refine_user_prompt"].toPlainText() == "Keep these tag names."


def test_qwen_instruction_prompts_are_not_limited_to_training_caption_length(window, tmp_path):
    project = structured_project(window, tmp_path, count=1)
    long_instruction = "Detailed instruction " * 150
    for key in ("system_prompt", "user_prompt", "refine_system_prompt", "refine_user_prompt"):
        window.caption_form.controls[key].setPlainText(long_instruction)
        assert window.caption_form.controls[key].toPlainText() == long_instruction
    assert window.save_caption_settings()
    saved = json.loads((project.root / "caption-prompts.json").read_text())
    assert all(saved["prompt_presets"][window._prompt_preset][key] == long_instruction
               for key in ("system_prompt", "user_prompt", "refine_system_prompt", "refine_user_prompt"))


def install_server(window, monkeypatch, callback):
    calls = []

    class Server:
        def __init__(self, config): self.config = config
        def start(self, cancel): calls.append(("start",))
        def stop(self): calls.append(("stop",))
        def caption(self, image, cancel):
            calls.append((image.name, self.config.system_prompt))
            return callback(self, image, cancel)
        def refine(self, image, current, cancel):
            calls.append((image.name, self.config.refine_system_prompt, current))
            return callback(self, image, cancel)

    monkeypatch.setattr(desktop.CaptionConfig, "validate", lambda self: [])
    monkeypatch.setattr(desktop, "CaptionServer", Server)
    window.caption_form.controls["system_prompt"].setPlainText("Description request")
    window._prompt_presets["description"]["system_prompt"] = "Description request"
    window._prompt_presets["tags"]["system_prompt"] = "Tags request"
    return calls


def test_selected_pair_generation_uses_two_requests_per_image_one_server_and_strict_limits(window, qt_app, tmp_path, monkeypatch):
    project = structured_project(window, tmp_path)
    window.images.item(1).setSelected(True)
    calls = install_server(window, monkeypatch, lambda server, image, cancel:
        ("Description " if server.config.system_prompt == "Description request" else "Tags ") + "detail " * 100)
    window.gen_both_button.click()
    wait_until(qt_app, lambda: window.task is None)
    assert calls[0] == ("start",) and calls[-1] == ("stop",)
    assert [call[0] for call in calls[1:-1]] == ["Img-1.png", "Img-1.png", "Img-2.png", "Img-2.png"]
    assert [call[1] for call in calls[1:-1]] == ["Description request", "Tags request"] * 2
    for entry in project.entries:
        assert window.local_counter.count(project.caption_body(entry.id, "description")).valid
        assert window.local_counter.count(project.caption_body(entry.id, "tags")).valid
        assert not entry.caption_incomplete_reason
    assert not window.test_errors


def test_second_request_failure_does_not_commit_first_section(window, qt_app, tmp_path, monkeypatch):
    project = structured_project(window, tmp_path, count=1)
    before = project.caption_text(1)

    def generate(server, image, cancel):
        if server.config.system_prompt == "Tags request":
            raise CaptionError("Tags request failed")
        return "A new description."

    calls = install_server(window, monkeypatch, generate)
    window.gen_both_button.click()
    wait_until(qt_app, lambda: window.task is None)
    assert project.caption_text(1) == before
    assert window.caption.toPlainText() == "Description for image 1."
    assert calls[-1] == ("stop",)
    assert any("Tags request failed" in error for error in window.test_errors)


def test_cancellation_between_pair_requests_preserves_entire_previous_pair(window, qt_app, tmp_path, monkeypatch):
    project = structured_project(window, tmp_path, count=1)
    before = project.caption_text(1)

    def generate(server, image, cancel):
        cancel.set()
        return "Uncommitted description."

    calls = install_server(window, monkeypatch, generate)
    window.gen_both_button.click()
    wait_until(qt_app, lambda: window.task is None)
    assert project.caption_text(1) == before
    assert len(calls) == 3
    assert calls[-1] == ("stop",)


@pytest.mark.parametrize("existing_words", [0, 2, 70, 75])
def test_generated_append_fits_comma_separated_words_without_replacing_user_text(window, qt_app, tmp_path, monkeypatch, existing_words):
    project = structured_project(window, tmp_path, count=1)
    original = " ".join(["old"] * existing_words)
    project.save_caption_body(1, "tags", original)
    window.reload_captions()
    window.caption_view.setCurrentIndex(1)
    calls = install_server(window, monkeypatch, lambda *args: "new " * 28 + "new\nnew")
    window.gen_append_button.click()
    wait_until(qt_app, lambda: window.task is None)
    appended = min(30, 75 - existing_words)
    expected = ", ".join(filter(None, (original, " ".join(["new"] * appended))))
    assert project.caption_body(1, "tags") == expected
    assert project.caption_body(1, "description") == "Description for image 1."
    assert len(calls) == 3 and not window.test_errors


@pytest.mark.parametrize("modifier,end_row,rows", [
    (Qt.KeyboardModifier.ControlModifier, 0, [0, 2]),
    (Qt.KeyboardModifier.ShiftModifier, 1, [1, 2]),
])
def test_caption_selected_honors_ctrl_shift_selection_with_mandatory_trim(window, qt_app, tmp_path, monkeypatch, modifier, end_row, rows):
    project, _ = imported_project(tmp_path, 4)
    for entry in project.entries:
        project.save_caption_body(entry.id, "description", f"Original {entry.id}")
    window.set_project(project)
    for row, keys in [(2, Qt.KeyboardModifier.NoModifier), (end_row, modifier)]:
        center = window.images.visualItemRect(window.images.item(row)).center()
        QTest.mouseClick(window.images.viewport(), Qt.MouseButton.LeftButton, keys, center)
    assert sorted(window.images.row(item) for item in window.images.selectedItems()) == rows
    calls = install_server(window, monkeypatch, lambda *args: "detail " * 100)
    window.auto_caption(False)
    wait_until(qt_app, lambda: window.task is None)
    assert [call[0] for call in calls[1:-1]] == [f"Img-{row + 1}.png" for row in rows]
    for row, entry in enumerate(project.entries):
        text = project.caption_body(entry.id, "description")
        assert text == window.local_counter.truncate("detail " * 100) if row in rows else text == f"Original {entry.id}"
    assert window.images.currentRow() == end_row and not window.test_errors


def test_refine_target_uses_existing_body_and_preserves_other_section(window, qt_app, tmp_path, monkeypatch):
    project = structured_project(window, tmp_path, count=1)
    window.caption_view.setCurrentIndex(0)
    old_tags = project.caption_body(1, "tags")
    calls = install_server(window, monkeypatch, lambda *args: "A refined description.")
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    window.auto_caption(False, refine=True)
    wait_until(qt_app, lambda: window.task is None)
    assert len(calls) == 3 and calls[1][2] == "Description for image 1."
    assert project.caption_body(1, "description") == "A refined description."
    assert project.caption_body(1, "tags") == old_tags
    assert not window.test_errors


def test_empty_only_generation_fills_missing_section_and_keeps_finished_body(window, qt_app, tmp_path, monkeypatch):
    project = structured_project(window, tmp_path, count=1)
    project.clear_captions([1], target="tags")
    window.reload_captions()
    before = project.caption_body(1, "description")
    calls = install_server(window, monkeypatch, lambda *args: "Blue, Square")
    window.caption_all_empty_button.click()
    wait_until(qt_app, lambda: window.task is None)
    assert len(calls) == 3
    assert calls[1][1] == "Tags request"
    assert project.caption_body(1, "description") == before
    assert project.caption_body(1, "tags") == "Blue, Square"


def test_targeted_generation_keeps_other_sections_warning_until_that_section_is_replaced(window, qt_app, tmp_path, monkeypatch):
    project = structured_project(window, tmp_path, count=1)
    reason = "Description: Generation did not finish."
    project.save_generated_bodies(1, {"description": "A partial description."}, reason)
    window.reload_captions()
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: QMessageBox.StandardButton.Ok)
    install_server(window, monkeypatch, lambda *args: "A complete replacement.")
    window.caption_view.setCurrentIndex(1)
    window.auto_caption(False)
    wait_until(qt_app, lambda: window.task is None)
    assert project.entries[0].caption_incomplete_reason == reason
    assert project.caption_body(1, "description") == "A partial description."
    window.caption_view.setCurrentIndex(0)
    window.auto_caption(False)
    wait_until(qt_app, lambda: window.task is None)
    assert not project.entries[0].caption_incomplete_reason
    assert not window.test_errors


def test_inline_manual_tools_follow_view_and_selected_scope_and_skip_locks(window, qt_app, tmp_path, monkeypatch):
    project = structured_project(window, tmp_path, count=3)
    project.set_caption_locked(2, True)
    window.reload_captions()
    window.images.item(1).setSelected(True)
    assert window.caption_workflow.currentText() == "Generate:Description/Tags"
    assert window.generate_tools.isVisible() and not window.manual_tools.isVisible()
    choose(window.caption_workflow, "manual")
    assert window.caption_workflow.currentText() == "Manual:Description/Tags"
    assert window.manual_tools.isVisible() and not window.generate_tools.isVisible()
    assert not window.caption.isReadOnly()
    window.caption_view.setCurrentIndex(1)
    assert not window.tags_caption.isReadOnly()
    window.bulk_text.setPlainText("Night")
    choose(window.bulk_operation, "append")
    assert window.bulk_apply.text() == "Append to Tags (1)"
    window.bulk_apply.click()
    wait_until(qt_app, lambda: window.task is None)
    assert [project.caption_body(n, "tags") for n in (1, 2, 3)] == [
        "Image 1, Blue, Night", "Image 2, Blue", "Image 3, Blue"]
    window.caption_view.setCurrentIndex(0)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: pytest.fail("Manual tools apply inline"))
    choose(window.bulk_scope, "all")
    choose(window.bulk_operation, "set")
    assert window.bulk_apply.text() == "Set Description (2)"
    window.bulk_apply.click()
    wait_until(qt_app, lambda: window.task is None)
    assert [project.caption_body(n, "description") for n in (1, 2, 3)] == [
        "Night", "Description for image 2.", "Night"]


def test_structured_export_has_per_body_metadata_without_duplicate_images(window, tmp_path):
    project = structured_project(window, tmp_path)
    buckets = project.finalize_buckets_in_project(window.local_counter)
    assert sum(len(list(bucket.glob("*.png"))) for bucket in buckets) == len(project.entries)
    for bucket in buckets:
        metadata = verify_finalized(bucket)
        assert metadata["caption_format"] == "structured"
        for entry in metadata["entries"]:
            assert set(entry["caption_sections"]) == {"description", "tags"}
            assert all(section["tokens"]["clip_l"] <= 77 for section in entry["caption_sections"].values())


def test_enlarged_view_returns_to_last_image_and_active_tags_editor(window, qt_app, tmp_path):
    from sdxl_trainer.image_preview import ImageViewer
    project = structured_project(window, tmp_path)
    window.caption_tabs.setCurrentIndex(1)
    window.enlarge_preview()
    qt_app.processEvents()
    viewer = next(dialog for dialog in window.findChildren(ImageViewer) if dialog.isVisible())
    QTest.keyClick(viewer.view, Qt.Key.Key_Right)
    QTest.keyClick(viewer.view, Qt.Key.Key_Escape)
    qt_app.processEvents()
    assert window.entry_id == project.entries[1].id
    assert window.tags_caption.toPlainText() == project.caption_body(2, "tags")
    assert qt_app.focusWidget() is window.tags_caption
    assert window.tags_caption.textCursor().atEnd()


def test_runtime_descriptor_enables_local_editing_then_releases_process(window, qt_app, tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from sdxl_trainer.tokens import TOKENIZER_DESCRIPTOR_VERSION, TOKENIZER_ENGINE_VERSION
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "<|startoftext|>": 1, "<|endoftext|>": 2}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(
        single="<|startoftext|> $A <|endoftext|>",
        special_tokens=[("<|startoftext|>", 1), ("<|endoftext|>", 2)],
    )
    descriptor = {"version": TOKENIZER_DESCRIPTOR_VERSION, "engine_version": TOKENIZER_ENGINE_VERSION,
                  "max_length": 77, "metadata": {"tokenizer_sha256": "a" * 64, "tokenizer_2_sha256": "b" * 64},
                  "tokenizers": [{"backend": backend.to_str(), "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 2}] * 2}
    ready = {"ready": True, "max_length": 77, "metadata": descriptor["metadata"], "descriptor": descriptor}
    executable = fake_token_python(tmp_path, f"import json, sys\nprint(json.dumps({ready!r}), flush=True)\nsys.stdin.read()\n")
    project, _ = imported_project(tmp_path, 1)
    project.save_caption_body(1, "description", "three caption words")
    window.set_project(project)
    monkeypatch.setattr(window, "request_token_count", REAL_REQUEST_TOKEN_COUNT.__get__(window))
    window.stop_tokens()
    window.runtime.set_value(executable)
    window.model_field.set_value(tmp_path / "local-model")
    wait_until(qt_app, lambda: window.local_counter is not None and window.token_process is None)
    assert window.local_counter.metadata["tokenizer_sha256"] == "a" * 64
    assert "CLIP-L 5/77" in window.tokens_label.text()
    assert not window.caption.isReadOnly()
    window.caption.setPlainText("changed caption")
    window.request_token_count()
    assert "CLIP-L 4/77" in window.tokens_label.text()
    assert not window.test_errors
