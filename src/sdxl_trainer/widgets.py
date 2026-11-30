from __future__ import annotations

from dataclasses import fields
from pathlib import Path
import re
import threading

from PySide6.QtCore import Qt, QThread, Signal, QSignalBlocker
from PySide6.QtGui import QColor, QSyntaxHighlighter, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLineEdit, QMenu, QPlainTextEdit, QPushButton, QSpinBox, QWidget,
)

from . import file_dialogs
from .caption_policy import LABELS as CAPTION_LABELS, check_caption_body
from .theme import FILE_DIALOG_OPTIONS


class Task(QThread):
    result = Signal(object)
    failed = Signal(str)
    progress = Signal(str)

    def __init__(self, function, parent=None):
        super().__init__(parent)
        self.function = function
        self.cancel = threading.Event()

    def run(self):
        try:
            value = self.function(self)
            self.result.emit(value)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class PathField(QWidget):
    changed = Signal(str)
    path_selected = Signal(str, str)

    def __init__(self, value="", kind="directory", parent=None):
        super().__init__(parent)
        self.kind = kind
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit(str(value))
        self.edit.setPlaceholderText("Choose a local path…")
        button = QPushButton("Browse…")
        button.setFixedWidth(94)
        button.clicked.connect(self.browse)
        self.edit.textChanged.connect(self.changed)
        layout.addWidget(self.edit, 1)
        layout.addWidget(button)

    def browse(self):
        if self.kind == "directory":
            path = file_dialogs.get_existing_directory(self, "Choose folder", self.value(), options=FILE_DIALOG_OPTIONS)
        elif self.kind == "save":
            path, _ = file_dialogs.get_save_file_name(self, "Save checkpoint", self.value(), "Safetensors (*.safetensors)", options=FILE_DIALOG_OPTIONS)
        else:
            path, _ = file_dialogs.get_open_file_name(self, "Choose local file", self.value(), options=FILE_DIALOG_OPTIONS)
        if path:
            previous = self.value()
            self.set_value(path)
            self.path_selected.emit(self.value(), previous)

    def value(self):
        return self.edit.text().strip()

    def set_value(self, value):
        self.edit.setText(str(value))


CHOICES = {
    "mode": ["lora", "full"], "precision": ["bf16", "fp32"],
    "device": ["cuda", "cpu"], "optimizer": ["adamw", "adamw_disk", "sgd"],
    "lr_scheduler": ["constant", "linear", "cosine"],
    "flash_attention": ["auto", "on", "off"],
}

# The values are part of saved recipes and checkpoint identities; keep them
# stable while giving the user plain-language choices in the interface.
CHOICE_LABELS = {
    "caption_policy": CAPTION_LABELS,
    "optimizer": {
        "adamw_disk": "Disk AdamW · FP32 moments / masters",
        "paged_adamw8bit": "Paged AdamW · 8-bit moments (direct weights)",
        "adamw": "AdamW · device memory",
        "sgd": "SGD · device memory",
    },
    "component_offload": {
        "none": "No component offload",
        "text_encoders_cpu": "Text encoders on CPU",
        "text_and_vae_cpu": "Text encoders and VAE on CPU",
        "text_cpu_staged_unet": "Text encoders on CPU; move UNet for VAE",
        "stage_unet_gpu_text": "Text encoders on GPU; move UNet for VAE",
    },
}


class CompactDoubleSpinBox(QDoubleSpinBox):
    """Keep the configured decimal precision without visually padding every value."""

    def textFromValue(self, value):
        text = super().textFromValue(value)
        decimal = self.locale().decimalPoint()
        return text.rstrip("0").rstrip(decimal) if decimal in text else text


class ConfigForm(QWidget):
    """Every public backend dataclass field gets an editable, typed control."""

    def __init__(self, config, names=None, parent=None, *, spell_checker=None):
        super().__init__(parent)
        self.controls = {}
        layout = QFormLayout(self)
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for field in fields(config):
            name = field.name
            if names is not None and name not in names:
                continue
            value = getattr(config, name)
            label = field.metadata.get("label", name.replace("_", " ").capitalize())
            help_text = field.metadata.get("help", name.replace("_", " "))
            if isinstance(value, bool):
                widget = QCheckBox()
                widget.setChecked(value)
            elif "choices" in field.metadata or name in CHOICES:
                widget = QComboBox()
                choices = field.metadata.get("choices", CHOICES.get(name, []))
                labels = CHOICE_LABELS.get(name)
                if labels is None:
                    widget.addItems(choices)
                    widget.setCurrentText(str(value))
                else:
                    for choice in choices:
                        widget.addItem(labels.get(choice, choice), choice)
                    index = widget.findData(value)
                    if index >= 0:
                        widget.setCurrentIndex(index)
            elif isinstance(value, int):
                widget = QSpinBox()
                widget.setRange(int(field.metadata.get("min", -1 if name in {"seed", "gpu_layers", "repeat_last_n"} else 0)),
                                min(2_000_000_000, int(field.metadata.get("max", 2_000_000_000))))
                widget.setValue(value)
            elif isinstance(value, float):
                widget = CompactDoubleSpinBox()
                widget.setDecimals(int(field.metadata.get("decimals", 10)))
                widget.setRange(float(field.metadata.get("min", -1e6)), float(field.metadata.get("max", 1e6)))
                widget.setSingleStep(0.00001 if "lr" in name or "rate" in name else 0.05)
                widget.setValue(value)
            elif name in {"system_prompt", "user_prompt", "refine_system_prompt", "refine_user_prompt"}:
                widget = SpellCheckedEditor(spell_checker) if spell_checker is not None else QPlainTextEdit()
                widget.setPlainText(str(value))
                widget.setMinimumHeight(110)
                widget.setMaximumHeight(170)
                # A blank editor still shows what its project-local reset uses.
                from .captioning import CaptionConfig
                widget.setPlaceholderText(getattr(CaptionConfig(), name))
            elif name.endswith(("_path", "_dir", "_from", "_executable")):
                kind = "file" if name in {"server_executable", "mmproj_path"} else "directory"
                if name == "model_path" and hasattr(config, "mmproj_path"):
                    kind = "file"
                widget = PathField(value or "", kind=kind)
            else:
                widget = QLineEdit("" if value is None else str(value))
            widget.setToolTip(help_text)
            layout.addRow(label, widget)
            self.controls[name] = widget

    def values(self):
        result = {}
        for name, widget in self.controls.items():
            if isinstance(widget, QCheckBox):
                value = widget.isChecked()
            elif isinstance(widget, QComboBox):
                value = widget.currentData() if name in CHOICE_LABELS else widget.currentText()
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                value = widget.value()
            elif isinstance(widget, QPlainTextEdit):
                value = widget.toPlainText()
            elif isinstance(widget, PathField):
                value = widget.value()
            else:
                value = widget.text()
            result[name] = value
        return result

    def set_values(self, values):
        for name, value in values.items():
            widget = self.controls.get(name)
            if widget is None:
                continue
            if isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QComboBox):
                if name in CHOICE_LABELS:
                    index = widget.findData(value)
                    if index >= 0:
                        widget.setCurrentIndex(index)
                else:
                    widget.setCurrentText(str(value))
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                widget.setValue(value)
            elif isinstance(widget, QPlainTextEdit):
                widget.setPlainText(str(value))
            elif isinstance(widget, PathField):
                widget.set_value(value or "")
            else:
                widget.setText(str(value))


class SpellHighlighter(QSyntaxHighlighter):
    def __init__(self, document, checker):
        super().__init__(document)
        self.checker = checker
        self.mark = QTextCharFormat()
        self.mark.setUnderlineColor(QColor("#fb8798"))
        self.mark.setUnderlineStyle(QTextCharFormat.UnderlineStyle.SpellCheckUnderline)

    def highlightBlock(self, text):
        if not self.checker.available:
            return
        for start, length, _ in self.checker.misspellings(text):
            # Qt offsets count UTF-16 code units, Python offsets count codepoints.
            qt_start = len(text[:start].encode("utf-16-le")) // 2
            qt_length = len(text[start:start + length].encode("utf-16-le")) // 2
            self.setFormat(qt_start, qt_length, self.mark)


class SpellCheckedEditor(QPlainTextEdit):
    def __init__(self, checker, parent=None):
        super().__init__(parent)
        self.checker = checker
        self.highlighter = SpellHighlighter(self.document(), checker)

    def contextMenuEvent(self, event):
        menu = self.createStandardContextMenu()
        cursor = self.cursorForPosition(event.pos())
        cursor.select(QTextCursor.SelectionType.WordUnderCursor)
        word = cursor.selectedText()
        if not self.isReadOnly() and word and self.checker.available and not self.checker.check(word):
            suggestions = self.checker.suggest(word)[:8]
            spelling = menu.addMenu("Spelling suggestions")
            for suggestion in suggestions:
                action = spelling.addAction(suggestion)
                action.triggered.connect(lambda checked=False, s=suggestion, c=QTextCursor(cursor): self._replace_spelling(c, s))
            if not suggestions:
                spelling.addAction("No suggestions").setEnabled(False)
        menu.exec(event.globalPos())

    def _replace_spelling(self, cursor, text):
        if not self.isReadOnly():
            cursor.insertText(text)


class CaptionEditor(SpellCheckedEditor):
    limit_notice = Signal(str)

    def __init__(self, checker, parent=None):
        super().__init__(checker, parent)
        self.setPlaceholderText("Caption the processed image. Edits are saved automatically.")
        self.setMinimumHeight(130)
        self.counter = None
        self._requested_readonly = False
        super().setReadOnly(True)
        self._checking_limit = False
        self._loading_caption = False
        self._valid_text = ""
        self._valid_position = 0
        self.textChanged.connect(self._enforce_limit)
        self.cursorPositionChanged.connect(self._remember_cursor)

    def set_counter(self, counter):
        self.counter = counter
        super().setReadOnly(self._requested_readonly or counter is None)

    def setReadOnly(self, readonly):
        self._requested_readonly = bool(readonly)
        super().setReadOnly(bool(readonly) or getattr(self, "counter", None) is None)

    def load_caption(self, text):
        """Load authoritative text without treating it as a user insertion."""
        self._loading_caption = True
        try:
            self.setPlainText(text)
            self._valid_text = text
            self._valid_position = 0
        finally:
            self._loading_caption = False

    def _remember_cursor(self):
        if not self._checking_limit and self.toPlainText() == self._valid_text:
            self._valid_position = self.textCursor().position()

    def _fits(self, text):
        try:
            check_caption_body(text)
            return self.counter.count(text).valid
        except (ValueError, TypeError):
            return False

    def _candidate(self, text, cursor=None):
        cursor = cursor or self.textCursor()
        full = self.toPlainText().encode("utf-16-le")
        return (full[:cursor.selectionStart() * 2].decode("utf-16-le") + text
                + full[cursor.selectionEnd() * 2:].decode("utf-16-le"))

    def keyPressEvent(self, event):
        text = event.text()
        control = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if self.counter is not None and not self.isReadOnly() and text and not control:
            if text == "\r":
                text = "\n"
            if all(char >= " " or char == "\n" for char in text) and not self._fits(self._candidate(text)):
                self.limit_notice.emit("77-token limit reached. Shorten or replace existing text to add more.")
                event.accept()
                return
        super().keyPressEvent(event)

    def _replace_spelling(self, cursor, text):
        if self.counter is not None and not self._fits(self._candidate(text, cursor)):
            self.limit_notice.emit("Spelling replacement exceeds the 77-token limit.")
            return
        super()._replace_spelling(cursor, text)

    def _enforce_limit(self):
        if self._loading_caption or self._checking_limit or self.counter is None:
            return
        text = self.toPlainText()
        if self._fits(text):
            self._valid_text = text
            self._valid_position = self.textCursor().position()
            return
        self._checking_limit = True
        try:
            with QSignalBlocker(self):
                self.undo()
                if self.toPlainText() != self._valid_text:
                    self.setPlainText(self._valid_text)
                cursor = self.textCursor()
                cursor.setPosition(min(self._valid_position, self.document().characterCount() - 1))
                self.setTextCursor(cursor)
        finally:
            self._checking_limit = False
        self.limit_notice.emit("Caption must fit both CLIP tokenizers within 77 tokens. Model start/end markers are added automatically.")

    def insertFromMimeData(self, source):
        if self.isReadOnly() or self.counter is None or not source.hasText():
            return super().insertFromMimeData(source)
        cursor = self.textCursor()
        full = self.toPlainText()
        # QTextCursor offsets are UTF-16 positions.
        encoded = full.encode("utf-16-le")
        before = encoded[:cursor.selectionStart() * 2].decode("utf-16-le")
        after = encoded[cursor.selectionEnd() * 2:].decode("utf-16-le")
        inserted = source.text()
        try:
            check_caption_body(before + inserted + after)
        except ValueError:
            self.limit_notice.emit("Paste rejected: put only caption text in this field. Section headings and model markers are added automatically.")
            return
        if self._fits(before + inserted + after):
            return super().insertFromMimeData(source)
        from .tokens import _can_end_unicode_prefix
        ends = [0] + [i for i in range(1, len(inserted) + 1) if _can_end_unicode_prefix(inserted, i)]
        low, high = 0, len(ends)
        while low < high:
            middle = (low + high) // 2
            if self._fits(before + inserted[:ends[middle]] + after):
                low = middle + 1
            else:
                high = middle
        end = ends[max(0, low - 1)]
        while end and not self._fits(before + inserted[:end] + after):
            end -= 1
        if end:
            cursor.insertText(inserted[:end])
