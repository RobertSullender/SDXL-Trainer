"""Native structured caption workflows with exact fixture tokenization and no model weights."""
import json
from threading import Event

from PIL import Image
from PySide6.QtCore import QMimeData, Qt
from PySide6.QtGui import QInputMethodEvent, QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QInputDialog, QMessageBox
import pytest

from sdxl_trainer import app as desktop, dataset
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


@pytest.fixture
def cold_import_runtime(window, tmp_path, monkeypatch):
    """Use the desktop's real QProcess and hold its first descriptor until import starts."""
    from test_tokens import rust_descriptor

    descriptor = rust_descriptor()
    ready = {"ready": True, "max_length": 77, "metadata": descriptor["metadata"], "descriptor": descriptor}
    response = tmp_path / "token-response.json"
    executable = fake_token_python(tmp_path, f"""
import sys, time
from pathlib import Path
response = Path({str(response)!r})
while not response.exists():
    time.sleep(0.01)
print(response.read_text(), flush=True)
sys.stdin.read()
""")
    monkeypatch.setattr(window, "request_token_count", REAL_REQUEST_TOKEN_COUNT.__get__(window))
    window.stop_tokens()
    window.runtime.set_value(executable)
    window.shared_training_model.set_values({"model_path": str(tmp_path / "local-model")})

    def respond(*, fail=False):
        stage = response.with_suffix(".tmp")
        stage.write_text(json.dumps({"error": "Tokenizer fixture failed"} if fail else ready))
        stage.replace(response)

    yield respond
    respond()


@pytest.mark.parametrize(("folder", "review", "fail_first"), [
    (False, False, False), (True, False, False), (False, True, False), (True, True, False),
    (True, False, True), (True, True, True),
], ids=["files", "folder", "review-files", "review-folder", "retry-folder", "resume-review"])
def test_first_import_keeps_paired_text_during_tokenizer_startup(
        window, qt_app, tmp_path, monkeypatch, cold_import_runtime, folder, review, fail_first):
    project = DatasetProject.create(tmp_path / "draft")
    window.set_project(project, created=True)
    assert window.token_process is not None and window.local_counter is None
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
        def __init__(self, *args, session_state, save_callback, **kwargs):
            self.session_state = session_state
            self.save_callback = save_callback

        def exec(self):
            reviews.append([row["status"] for row in self.session_state["rows"]])
            for row in self.session_state["rows"]:
                row["status"] = "Approved"
            self.save_callback(self.session_state)
            return QDialog.DialogCode.Accepted

        def deleteLater(self):
            pass

    monkeypatch.setattr(desktop, "CropReviewDialog", Review)
    read_pair = Event()
    read_sidecar = dataset._read_caption_sidecar
    def read_with_signal(source):
        text = read_sidecar(source)
        if source == valid:
            read_pair.set()
        return text
    monkeypatch.setattr(dataset, "_read_caption_sidecar", read_with_signal)
    assert window.review_crops.isChecked()
    window.review_crops.setChecked(review)
    window.import_images(folder)
    wait_until(qt_app, read_pair.is_set)
    assert window.local_counter is None
    cold_import_runtime(fail=fail_first)
    if fail_first:
        wait_until(qt_app, lambda: window.task is None and bool(window.test_errors))
        assert "tokenizer" in window.test_errors.pop().lower()
        assert not project.entries and not list(project.image_dir.glob("Img-*"))
        cold_import_runtime()
        if review:
            assert window.resume_crops_button.isEnabled()
            window.resume_crop_review()
            assert reviews[-1] == ["Approved", "Approved"]
        else:
            window.import_images(folder)
    wait_until(qt_app, lambda: len(project.entries) == 2 and window.task is None)
    assert len(reviews) == (1 + int(fail_first) if review else 0)
    assert len(project.caption_body(1, "description").split()) == 90
    assert project.caption_body(1, "tags") == "Orange"
    assert project.caption_body(2, "description") == project.caption_body(2, "tags") == ""
    assert window.status.text() == "Imported 2 images." and not window.test_errors
    assert all(path.read_bytes() == original for path, original in original_bytes.items())


def test_fresh_project_prompt_presets_match_their_reset_defaults(window, tmp_path):
    from sdxl_trainer.project_prompts import default_prompt_presets, PROMPT_KEYS
    expected = default_prompt_presets()
    assert {key: window.caption_form.controls[key].toPlainText() for key in PROMPT_KEYS} == expected["description"]
    project = DatasetProject.create(tmp_path / "fresh-defaults")
    window.set_project(project, created=True)
    assert window._prompt_presets == expected
    for preset in expected:
        choose(window.prompt_preset, preset)
        assert {key: window.caption_form.controls[key].toPlainText() for key in PROMPT_KEYS} == expected[preset]
        for key in PROMPT_KEYS:
            window.caption_form.controls[key].setPlainText(f"My {preset} {key}")
    window.reset_all_caption_settings()
    assert window._prompt_presets == expected
    assert json.loads((project.root / "caption-prompts.json").read_text())["prompt_presets"] == expected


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
    assert not window.caption_form.controls["trim_generated_captions"].isChecked()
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


def test_editor_can_backspace_through_a_token_increase_and_save_the_draft(window, qt_app, tmp_path):
    project = structured_project(window, tmp_path, count=1)
    from sdxl_trainer.tokens import TokenCounter
    from test_tokens import Tokenizer

    class CompoundTokenizer(Tokenizer):
        def __call__(self, text, **kwargs):
            result = super().__call__(text, **kwargs)
            if "starfish" in text:
                result["input_ids"].extend([4, 5, 6])
            return result

    counter = TokenCounter(Tokenizer(), CompoundTokenizer())
    window.local_counter = project.caption_counter = counter
    editor = window.caption
    editor.set_counter(counter)
    suffix = " word" * 73
    editor.setPlainText("star fish" + suffix)
    assert "CLIP-G 77/77" in window.tokens_label.text()
    assert not window.tokens_label.styleSheet()
    cursor = editor.textCursor()
    cursor.setPosition(5)
    editor.setTextCursor(cursor)
    QTest.keyClick(editor, Qt.Key.Key_Backspace)
    assert editor.toPlainText() == "starfish" + suffix
    assert "CLIP-G 79/77" in window.tokens_label.text() and "Over limit" in window.tokens_label.text()
    assert "#ff8797" in window.tokens_label.styleSheet()
    assert window.save_caption()
    assert DatasetProject.open(project.root).caption_body(1, "description") == "starfish" + suffix
    QTest.keyClick(editor, Qt.Key.Key_Backspace)
    assert editor.toPlainText() == "stafish" + suffix
    assert "Over limit" not in window.tokens_label.text() and not window.tokens_label.styleSheet()
    assert window.save_caption()


def test_editor_paste_ime_and_model_marker_guards(window, qt_app, tmp_path):
    project, _ = imported_project(tmp_path, 1)
    window.set_project(project)
    editor = window.caption
    data = QMimeData()
    data.setText("word " * 120)
    notices = []
    editor.limit_notice.connect(notices.append)
    editor.insertFromMimeData(data)
    assert not notices and len(editor.toPlainText().split()) == 120
    before = editor.toPlainText()
    editor.moveCursor(QTextCursor.MoveOperation.End)
    event = QInputMethodEvent()
    event.setCommitString(" anotherword")
    qt_app.sendEvent(editor, event)
    assert editor.toPlainText() == before + " anotherword"
    data.setText("<|endoftext|>")
    editor.insertFromMimeData(data)
    assert editor.toPlainText() == before + " anotherword"
    assert window.save_caption()
    assert project.caption_body(1, "description") == editor.toPlainText().strip()


def test_overlong_spelling_edit_keeps_native_undo_and_redo(window, qt_app, tmp_path):
    project = structured_project(window, tmp_path, count=1)
    editor = window.caption
    full = " ".join(["word"] * 75)
    editor.load_caption(full)
    cursor = editor.textCursor()
    cursor.select(QTextCursor.SelectionType.WordUnderCursor)
    editor._replace_spelling(cursor, "two words")
    accepted = editor.toPlainText()
    assert accepted.startswith("two words ") and not window.local_counter.count(accepted).valid
    editor.undo()
    assert editor.toPlainText() == full
    editor.redo()
    assert editor.toPlainText() == accepted


def test_lock_overlong_pair_warns_and_cancel_preserves_both_drafts(window, qt_app, tmp_path, monkeypatch):
    project = structured_project(window, tmp_path, count=1)
    window.caption.setPlainText("detail " * 100)
    window.tags_caption.setPlainText("tag " * 80)
    questions = []
    answers = iter([QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Yes])
    def answer(*args):
        questions.append(args)
        return next(answers)
    monkeypatch.setattr(QMessageBox, "question", answer)
    window.caption_lock.click()
    assert not project.entries[0].caption_locked and not window.caption.isReadOnly()
    assert DatasetProject.open(project.root).caption_body(1, "description").split() == ["detail"] * 100
    assert project.caption_body(1, "tags").split() == ["tag"] * 80
    assert questions[0][4] == QMessageBox.StandardButton.Cancel
    for name in ("Description", "Tags"):
        assert name in questions[0][2]
    window.caption_lock.click()
    assert len(questions) == 2 and window.caption_lock.isChecked()
    assert DatasetProject.open(project.root).entries[0].caption_locked
    assert window.caption.toPlainText().split() == ["detail"] * 75
    assert window.tags_caption.toPlainText().split() == ["tag"] * 75
    assert not window.tokens_label.styleSheet() and "CLIP-G 77/77" in window.tokens_label.text()
    window.caption_lock.click()
    window.caption_lock.click()
    assert len(questions) == 2 and window.caption.isReadOnly()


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


def test_selected_pair_generation_uses_two_requests_per_image_one_server_and_keeps_full_drafts(window, qt_app, tmp_path, monkeypatch):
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
        for section in ("description", "tags"):
            assert project.caption_body(entry.id, section) == section.title() + " " + " ".join(["detail"] * 100)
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
def test_generated_append_keeps_all_words_and_existing_text(window, qt_app, tmp_path, monkeypatch, existing_words):
    project = structured_project(window, tmp_path, count=1)
    original = " ".join(["old"] * existing_words)
    project.save_caption_body(1, "tags", original)
    window.reload_captions()
    window.caption_view.setCurrentIndex(1)
    calls = install_server(window, monkeypatch, lambda *args: "new " * 28 + "new\nnew")
    window.gen_append_button.click()
    wait_until(qt_app, lambda: window.task is None)
    expected = ", ".join(filter(None, (original, " ".join(["new"] * 30))))
    assert project.caption_body(1, "tags") == expected
    assert project.caption_body(1, "description") == "Description for image 1."
    assert len(calls) == 3 and not window.test_errors


@pytest.mark.parametrize("button,sections", [
    ("gen_both_button", ("description", "tags")),
    ("refine_captions_button", ("description",)),
    ("caption_all_empty_button", ("tags",)),
])
def test_generation_can_trim_each_target_before_saving(window, qt_app, tmp_path, monkeypatch, button, sections):
    project = structured_project(window, tmp_path)
    window.caption_form.controls["trim_generated_captions"].setChecked(True)
    if button == "caption_all_empty_button":
        project.clear_captions([1], target="tags")
        window.reload_captions()
    else:
        window.images.item(1).setSelected(True)
    original = {entry.id: project.caption_document(entry.id) for entry in project.entries}
    answer = " ".join(["detail"] * 100)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    install_server(window, monkeypatch, lambda *args: answer)
    getattr(window, button).click()
    wait_until(qt_app, lambda: window.task is None)
    for entry in project.entries:
        for section in ("description", "tags"):
            changed = section in sections and (button != "caption_all_empty_button" or entry.id == 1)
            expected = window.local_counter.truncate(answer) if changed else original[entry.id].body(section)
            assert project.caption_body(entry.id, section) == expected
    assert not window.test_errors


@pytest.mark.parametrize("existing_words,added", [(0, 75), (73, 2), (75, 0), (91, 0)])
def test_trimmed_generated_append_preserves_existing_text(window, qt_app, tmp_path, monkeypatch, existing_words, added):
    project = structured_project(window, tmp_path, count=1)
    before = " ".join(["original"] * existing_words)
    project.save_caption_body(1, "tags", before)
    window.reload_captions()
    window.caption_view.setCurrentIndex(1)
    window.caption_form.controls["trim_generated_captions"].setChecked(True)
    install_server(window, monkeypatch, lambda *args: "extra " * 90)
    window.gen_append_button.click()
    wait_until(qt_app, lambda: window.task is None)
    assert project.caption_body(1, "tags") == ", ".join(filter(None, [before, " ".join(["extra"] * added)]))
    if not added:
        assert "no fitting addition" in window.status.text()
    assert not window.test_errors


@pytest.mark.parametrize("modifier,end_row,rows", [
    (Qt.KeyboardModifier.ControlModifier, 0, [0, 2]),
    (Qt.KeyboardModifier.ShiftModifier, 1, [1, 2]),
])
def test_caption_selected_honors_ctrl_shift_selection_and_saves_full_draft(window, qt_app, tmp_path, monkeypatch, modifier, end_row, rows):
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
        expected = " ".join(["detail"] * 100) if row in rows else f"Original {entry.id}"
        assert text == expected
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
    assert window.bulk_operation.currentData() == "append"
    assert [window.bulk_operation.itemData(i) for i in range(window.bulk_operation.count())] == [
        "append", "prepend", "empty", "clear"]
    assert window.bulk_text.placeholderText() == "Text to apply to the bulk selection for Description..."
    window.caption_view.setCurrentIndex(1)
    assert not window.tags_caption.isReadOnly()
    assert window.bulk_text.placeholderText() == "Text to apply to the bulk selection for Tags..."
    window.bulk_text.setPlainText("Night")
    choose(window.bulk_operation, "append")
    assert window.bulk_apply.text() == "Append to Tags (1)"
    window.bulk_apply.click()
    wait_until(qt_app, lambda: window.task is None)
    assert window.bulk_text.toPlainText() == ""
    assert [project.caption_body(n, "tags") for n in (1, 2, 3)] == [
        "Image 1, Blue, Night", "Image 2, Blue", "Image 3, Blue"]
    window.bulk_text.setPlainText("No operation")
    window.bulk_operation.setCurrentIndex(-1)
    assert not window.bulk_apply.isEnabled()
    window.bulk_caption()
    assert window.task is None and project.caption_body(1, "tags") == "Image 1, Blue, Night"
    choose(window.bulk_operation, "append")
    window.caption_view.setCurrentIndex(0)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: pytest.fail("Appending is applied inline"))
    window.bulk_text.setPlainText("New detail")
    window.bulk_apply.click()
    wait_until(qt_app, lambda: window.task is None)
    assert [project.caption_body(n, "description") for n in (1, 2, 3)] == [
        "Description for image 1., New detail", "Description for image 2.", "Description for image 3."]


def test_manual_tabs_show_their_own_bulk_input_and_pending_text(window, qt_app, tmp_path):
    project = structured_project(window, tmp_path)
    choose(window.caption_workflow, "manual")
    desc = window.bulk_text
    desc.setPlainText("Keep this pending description.")
    bar = window.caption_view
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.tabRect(1).center())
    tags = window.bulk_text
    assert tags.isVisible() and not desc.isVisible()
    assert tags.toPlainText() == "" and tags.placeholderText().endswith("Tags...")
    assert tags.height() <= window.bulk_inputs.height()
    tags.setPlainText("\n".join(["Line of pending text"] * 8))
    tags.moveCursor(QTextCursor.MoveOperation.End)
    tags.ensureCursorVisible()
    assert tags.viewport().rect().intersects(tags.cursorRect())
    tags.setPlainText("Evening light")
    window.bulk_apply.click()
    wait_until(qt_app, lambda: window.task is None)
    assert tags.toPlainText() == "" and project.caption_body(1, "tags").endswith(", Evening light")
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.tabRect(0).center())
    assert desc.isVisible() and desc.toPlainText() == "Keep this pending description."
    assert desc.placeholderText().endswith("Description...")
    window.set_project(DatasetProject.create(tmp_path / "other"), created=True)
    assert desc.toPlainText() == tags.toPlainText() == ""


def test_manual_clear_requires_confirmation_each_time_and_clears_input_only_on_success(
        window, qt_app, tmp_path, monkeypatch):
    project = structured_project(window, tmp_path, count=3)
    project.set_caption_locked(2, True)
    window.reload_captions()
    window.images.item(1).setSelected(True)
    choose(window.caption_workflow, "manual")
    window.caption_view.setCurrentIndex(1)
    window.bulk_text.setPlainText("Keep until applied")
    choose(window.bulk_operation, "clear")
    original = [project.caption_body(i, "tags") for i in (1, 2, 3)]
    confirmations = []
    answers = iter([QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Yes,
                    QMessageBox.StandardButton.Cancel])
    def confirm(_parent, _title, message, buttons, default):
        assert "Tags" in message and "1 selected" in message
        assert buttons & QMessageBox.StandardButton.Yes and default == QMessageBox.StandardButton.Cancel
        confirmations.append(message)
        return next(answers)
    monkeypatch.setattr(QMessageBox, "question", confirm)
    window.bulk_apply.click()
    assert window.task is None and window.bulk_text.toPlainText() == "Keep until applied"
    assert [project.caption_body(i, "tags") for i in (1, 2, 3)] == original
    window.bulk_apply.click()
    wait_until(qt_app, lambda: window.task is None)
    assert [project.caption_body(i, "tags") for i in (1, 2, 3)] == ["", *original[1:]]
    assert window.bulk_text.toPlainText() == ""
    window.bulk_apply.click()
    assert len(confirmations) == 3
    assert project.caption_body(1, "description") == "Description for image 1."
    window.images.clearSelection()
    assert not window.bulk_apply.isEnabled()


def test_manual_keeps_input_after_failed_apply_and_preserves_work_in_other_fields(
        window, qt_app, tmp_path, monkeypatch):
    project = structured_project(window, tmp_path, count=2)
    choose(window.caption_workflow, "manual")
    window.images.item(1).setSelected(True)
    window.caption.setPlainText("Reviewed description")
    window.bulk_text.setPlainText("In a studio")
    def fail_apply(*args, **kwargs):
        raise OSError("Temporary write failure")
    monkeypatch.setattr(project, "apply_bulk_caption", fail_apply)
    window.bulk_apply.click()
    wait_until(qt_app, lambda: window.task is None)
    assert window.bulk_text.toPlainText() == "In a studio"
    assert window.test_errors and "write failure" in window.test_errors[-1]
    assert [project.caption_body(i, "description") for i in (1, 2)] == [
        "Reviewed description", "Description for image 2."]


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
