"""In-memory completions learned from the open draft's captions."""
from __future__ import annotations

from bisect import bisect_left, insort
from collections import Counter
import re
from threading import Event

from PySide6.QtCore import QObject, QEvent, QStringListModel, Qt, QThreadPool, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QListView

from .widgets import CaptionEditor


def _phrases(document):
    tags = {" ".join(part.split()) for part in re.split(r"[,，;；\n]", document.tags) if part.strip()}
    sentences = re.split(r"(?<=[.!?。！？])\s+|\n+", document.description)
    clauses = (part for sentence in sentences for part in re.split(r"[,，;；]", sentence))
    phrases = {" ".join(part.split()) for part in (*sentences, *clauses)}
    return tags | {phrase for phrase in phrases if any(char.isalnum() for char in phrase)}


class _Vocabulary:
    def __init__(self):
        self.by_image = {}
        self.counts = Counter()
        self.sorted_keys = None
        self.max_length = 0

    def update(self, image_id, phrases):
        previous = self.by_image.get(image_id, set())
        if previous == phrases:
            return
        for phrase in previous - phrases:
            self.counts[phrase] -= 1
            if not self.counts[phrase]:
                del self.counts[phrase]
                if self.sorted_keys is not None:
                    self.sorted_keys.pop(bisect_left(self.sorted_keys, (phrase.casefold(), phrase)))
        for phrase in phrases - previous:
            if not self.counts[phrase] and self.sorted_keys is not None:
                insort(self.sorted_keys, (phrase.casefold(), phrase))
            self.counts[phrase] += 1
            self.max_length = max(self.max_length, len(phrase.casefold()))
        self.by_image[image_id] = phrases

    def sort(self):
        self.sorted_keys = sorted((phrase.casefold(), phrase) for phrase in self.counts)

    def matching(self, prefix):
        if self.sorted_keys is None:
            self.sort()
        prefix = prefix.casefold()
        i = bisect_left(self.sorted_keys, (prefix, ""))
        candidates = []
        while i < len(self.sorted_keys):
            key, phrase = self.sorted_keys[i]
            if not key.startswith(prefix):
                break
            candidates.append((-self.counts[phrase], key, phrase))
            i += 1
        found = set()
        for _, key, phrase in sorted(candidates):
            if key not in found:
                yield phrase
                found.add(key)


class _ScanSignals(QObject):
    loaded = Signal(object, object)


class ProjectSuggestions(QObject):
    dismissed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.words = _Vocabulary()
        self._scan = None
        self._edits = {}
        self._destroyed = Event()
        self.destroyed.connect(self._destroyed.set)
        # A scan can finish while the desktop is closing. Its signal object
        # lives until the worker exits; Qt disconnects the deleted receiver.
        self._signals = _ScanSignals()
        self._signals.loaded.connect(self._finish, Qt.ConnectionType.QueuedConnection)

    def refresh(self, project):
        self.dismissed.emit()
        if self._scan is not None:
            self._scan.set()
        self.words = _Vocabulary()
        self._edits = {}
        self._scan = None
        if project is None or not project.entries:
            return
        entries = tuple(project.entries)
        stop = self._scan = Event()
        signals = self._signals
        destroyed = self._destroyed

        def scan():
            words = _Vocabulary()
            for entry in entries:
                if stop.is_set() or destroyed.is_set():
                    return
                try:
                    document = project.caption_document_for_entry(entry)
                except (OSError, ValueError):
                    continue
                words.update(entry.id, _phrases(document))
            words.sort()
            if not stop.is_set() and not destroyed.is_set():
                signals.loaded.emit(stop, words)

        QThreadPool.globalInstance().start(scan)

    def _finish(self, scan, words):
        if scan is self._scan:
            for image_id, phrases in self._edits.items():
                words.update(image_id, phrases)
            self.words = words
            self._edits = {}
            self._scan = None

    def remember(self, image_id, document):
        phrases = _phrases(document)
        self.words.update(image_id, phrases)
        if self._scan is not None:
            self._edits[image_id] = phrases

    def complete(self, before):
        # Use the longest matching phrase prefix. Fall back to a later word
        # so a tag also works inside a partially written sentence.
        if not self.words.max_length:
            return "", []
        # Keep an extra character so slicing within a word cannot create a
        # false boundary at the beginning of a long, unpunctuated sentence.
        tail = before[-(self.words.max_length + 1):]
        segment = tail.rsplit("\n", 1)[-1]
        for start in re.finditer(r"(?<![^\s,，;；.!?。！？])[^\s,，;；]", segment):
            prefix = segment[start.start():]
            if len(prefix) > self.words.max_length:
                continue
            matches = list(self.words.matching(prefix))
            if matches:
                return prefix, matches
        return "", []


class SuggestingCaptionEditor(CaptionEditor):
    def __init__(self, checker, suggestions):
        super().__init__(checker)
        self.suggestions = suggestions
        self.setTabChangesFocus(True)
        self.popup = QListView(self)
        self._options = QStringListModel(self.popup)
        self.popup.setModel(self._options)
        self.popup.setUniformItemSizes(True)
        self.popup.setEditTriggers(QListView.EditTrigger.NoEditTriggers)
        self.popup.setWindowFlags(Qt.WindowType.ToolTip | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.popup.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.popup.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.popup.setAccessibleName("Caption suggestions")
        self.popup.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.popup.clicked.connect(self._accept_suggestion)
        self.suggestions.dismissed.connect(self.popup.hide)
        self.cursorPositionChanged.connect(self.popup.hide)
        self.verticalScrollBar().valueChanged.connect(self.popup.hide)
        self.popup.hide()

    def _show_suggestions(self):
        cursor = self.textCursor()
        if self.isReadOnly() or not self.hasFocus() or cursor.hasSelection():
            self.popup.hide()
            return
        before = QTextCursor(cursor)
        before.movePosition(QTextCursor.MoveOperation.StartOfBlock, QTextCursor.MoveMode.KeepAnchor)
        prefix, matches = self.suggestions.complete(before.selectedText())
        if not prefix:
            self.popup.hide()
            return
        self._options.setStringList(matches)
        self.popup.setCurrentIndex(self._options.index(0))
        self._prefix = prefix
        rect = self.cursorRect()
        location = self.viewport().mapToGlobal(rect.bottomLeft())
        screen = self.screen().availableGeometry()
        width = min(screen.width(), max(170, min(490, 30 + max(
            self.fontMetrics().horizontalAdvance(value[:120]) for value in matches[:6]))))
        height = min(6, len(matches)) * self.popup.sizeHintForRow(0) + 4
        x = max(screen.left(), min(location.x(), screen.right() - width + 1))
        y = location.y()
        if y + height > screen.bottom() + 1:
            y -= height + rect.height()
        self.popup.setGeometry(x, max(screen.top(), y), width, height)
        self.popup.show()

    def _accept_suggestion(self, index=None):
        index = self.popup.currentIndex() if index is None else index
        if not index.isValid() or self.isReadOnly() or not self.popup.isVisible():
            return
        cursor = self.textCursor()
        prefix = self._prefix
        phrase = index.data()
        self.popup.hide()
        if not self.suggestions.words.counts[phrase] or cursor.hasSelection():
            return
        # Qt uses UTF-16 cursor offsets. Replace the prefix, including the
        # rest of a partly edited word, while keeping subsequent caption text.
        start = cursor.position() - len(prefix.encode("utf-16-le")) // 2
        probe = QTextCursor(cursor)
        if start < 0:
            return
        probe.setPosition(start, QTextCursor.MoveMode.KeepAnchor)
        if probe.selectedText() != prefix:
            return
        end = QTextCursor(cursor)
        end.movePosition(QTextCursor.MoveOperation.EndOfBlock, QTextCursor.MoveMode.KeepAnchor)
        after = end.selectedText()
        remainder = phrase[len(prefix):]
        existing = re.match(r"[\w'-]*", after).group()
        if remainder and after.startswith(remainder):
            existing = remainder
        else:
            # The next word boundary or punctuation can already complete the
            # suggestion, e.g. "A quiet v|. Next" -> "A quiet village. Next".
            following = after[len(existing):]
            if following:
                for boundary in re.finditer(r"[\W_]", remainder):
                    suffix = remainder[boundary.start():]
                    if following.startswith(suffix):
                        existing += suffix
                        break
        cursor.setPosition(cursor.position() + len(existing.encode("utf-16-le")) // 2)
        cursor.setPosition(start, QTextCursor.MoveMode.KeepAnchor)
        cursor.insertText(phrase)
        self.setTextCursor(cursor)

    def event(self, event):
        if (event.type() == QEvent.Type.KeyPress and hasattr(self, "popup")
                and self.popup.isVisible() and event.modifiers() == Qt.KeyboardModifier.NoModifier):
            key = event.key()
            if key == Qt.Key.Key_Tab:
                self._accept_suggestion()
            elif key == Qt.Key.Key_Escape:
                self.popup.hide()
            elif key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
                step = 1 if key == Qt.Key.Key_Down else -1
                row = (self.popup.currentIndex().row() + step) % self._options.rowCount()
                self.popup.setCurrentIndex(self._options.index(row))
            else:
                return super().event(event)
            event.accept()
            return True
        if (event.type() in (QEvent.Type.Hide, QEvent.Type.FocusOut, QEvent.Type.WindowDeactivate,
                             QEvent.Type.ReadOnlyChange) and hasattr(self, "popup")):
            self.popup.hide()
        return super().event(event)

    def keyPressEvent(self, event):
        super().keyPressEvent(event)
        if (event.text() and event.text().isprintable() or event.key() == Qt.Key.Key_Backspace) and not (
                event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)):
            self._show_suggestions()
        else:
            self.popup.hide()

    def inputMethodEvent(self, event):
        super().inputMethodEvent(event)
        if event.commitString():
            self._show_suggestions()
