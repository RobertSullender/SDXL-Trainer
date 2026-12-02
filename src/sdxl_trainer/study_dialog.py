"""Read-only study of a prepared draft, with cancellable local analysis."""
from __future__ import annotations

from html import escape
from threading import Event

from PySide6.QtCore import (
    QAbstractTableModel, QModelIndex, QObject, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal, Slot,
)
from PySide6.QtGui import QColor, QTextDocument
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QDialog, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QProgressBar, QPushButton, QSpinBox, QSplitter, QStyle, QStyledItemDelegate,
    QStyleOptionViewItem, QTableView, QTabWidget, QVBoxLayout, QWidget,
)

from .browser_thumbnails import ThumbnailIconProvider
from .caption_policy import LABELS
from .study import build_study


class _Result(QObject):
    ready = Signal(str, object, object, str)


class _Job(QRunnable):
    def __init__(self, lane, cancel, function):
        super().__init__()
        self.lane = lane
        self.cancel = cancel
        self.function = function
        self.result = _Result()

    def run(self):
        if self.cancel.is_set():
            return
        try:
            value, error = self.function(self.cancel.is_set), ""
        except Exception as exc:
            value, error = None, str(exc) or type(exc).__name__
        if not self.cancel.is_set():
            self.result.ready.emit(self.lane, self.cancel, value, error)


def _html(text, spans):
    """Paint matches using original spelling and Python character offsets."""
    bits = []
    end = 0
    for start, stop in spans:
        if stop <= end:
            continue
        bits.append(escape(text[end:max(end, start)]))
        bits.append('<span style="background-color:#654a90;color:#fff;">'
                    + escape(text[max(end, start):stop]) + '</span>')
        end = stop
    bits.append(escape(text[end:]))
    return ''.join(bits).replace('\n', '<br>')


class _BodyDelegate(QStyledItemDelegate):
    """Wrap full captions and highlight matches while preserving the row's native selection."""
    def _document(self, option, index):
        document = QTextDocument()
        document.setDocumentMargin(4)
        document.setDefaultFont(option.font)
        document.setTextWidth(max(30, option.rect.width()))
        text = index.data() or ""
        document.setHtml('<div style="color:#e7e8f4;white-space:pre-wrap">'
                         + _html(text, index.data(Qt.ItemDataRole.UserRole) or ()) + '</div>')
        return document

    def paint(self, painter, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        style = opt.widget.style() if opt.widget else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)
        painter.save()
        painter.setClipRect(option.rect)
        painter.translate(option.rect.topLeft())
        self._document(option, index).drawContents(painter)
        painter.restore()

    def sizeHint(self, option, index):
        return QSize(option.rect.width(), int(self._document(option, index).size().height()) + 2)


class _ShareDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        rect = option.rect.adjusted(6, 0, -6, 0)
        rect.setTop(rect.center().y() - 4)
        rect.setHeight(8)
        painter.save()
        painter.fillRect(rect, QColor("#303145"))
        percent = index.model().rows[index.row()].percent
        rect.setWidth(max(1, round(rect.width() * percent / 100)))
        painter.fillRect(rect, QColor("#9874f5"))
        painter.restore()


class _Rows(QAbstractTableModel):
    def __init__(self, headers, values, parent, entry=None, provider=None, spans=None):
        super().__init__(parent)
        self.headers = headers
        self.values = values
        self.entry = entry
        self.provider = provider
        self.spans = spans
        self.rows = ()
        self.header_tips = {}

    def replace(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return self.headers[section]
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.ToolTipRole:
            return self.header_tips.get(section)
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        record = self.rows[index.row()]
        column = index.column()
        if role == Qt.ItemDataRole.ToolTipRole:
            value = self.values(record)[column]
            return "<qt>" + escape(value).replace("\n", "<br>") + "</qt>" if value else None
        if role == Qt.ItemDataRole.DisplayRole:
            return self.values(record)[column]
        if role == Qt.ItemDataRole.DecorationRole and self.provider and column == 0:
            return self.provider.icon_for_path(str(self.entry(record).path))
        if role == Qt.ItemDataRole.UserRole and self.spans:
            return self.spans(record, column)
        return None


class _Table(QTableView):
    def __init__(self, headers, values, *, entry=None, provider=None, spans=None, caption_columns=()):
        super().__init__()
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(32)
        self.model_data = _Rows(headers, values, self, entry, provider, spans)
        self.setModel(self.model_data)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        if provider:
            self.setIconSize(QSize(78, 78))
            self.verticalHeader().setDefaultSectionSize(86)
            self.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
            self.setColumnWidth(0, 205)
            provider.thumbnails_ready.connect(self._thumbnail_ready)
            self.verticalScrollBar().valueChanged.connect(provider.clear_pending)
        self.caption_columns = caption_columns
        for col in caption_columns:
            self.setItemDelegateForColumn(col, _BodyDelegate(self))
        self.selectionModel().currentRowChanged.connect(self._fit_caption)
        self._expanded = None

    def fit_headers(self, columns):
        header = self.horizontalHeader()
        for column in columns:
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
            header.resizeSection(column, header.sectionSizeHint(column))

    @Slot(str)
    def _thumbnail_ready(self, _path):
        if self.isVisible():
            self.viewport().update()

    def _fit_caption(self, index, _previous=QModelIndex()):
        if not self.caption_columns:
            return
        if self._expanded is not None:
            self.setRowHeight(self._expanded, self.verticalHeader().defaultSectionSize())
            self._expanded = None
        if index.isValid():
            row = index.row()
            height = self.verticalHeader().defaultSectionSize()
            for col in self.caption_columns:
                cell = self.model().index(row, col)
                opt = QStyleOptionViewItem()
                self.initViewItemOption(opt)
                opt.rect = self.visualRect(cell)
                if opt.rect.width() > 0:
                    height = max(height, self.itemDelegateForColumn(col).sizeHint(opt, cell).height())
            self.setRowHeight(row, height)
            self._expanded = row

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.currentIndex().isValid():
            self._fit_caption(self.currentIndex())

    def replace(self, rows, *, first=False):
        if self._expanded is not None:
            self.setRowHeight(self._expanded, self.verticalHeader().defaultSectionSize())
            self._expanded = None
        self.model_data.replace(rows)
        if first and rows:
            self.selectRow(0)

    def current_record(self):
        index = self.currentIndex()
        return self.model_data.rows[index.row()] if index.isValid() else None


def _resolution(size):
    return f"{size[0]} × {size[1]}"


def _member_values(row):
    return (row.image + (" · locked" if row.locked else ""), row.description, row.tags)


def _copy_status(group, expected):
    count = len(group.rows)
    labels = []
    if expected and count != expected:
        labels.append(f"{abs(expected - count)} {'below' if count < expected else 'above'} target")
    if group.variants < count:
        labels.append("Repeated or missing caption")
    return ' · '.join(labels) or "—"


class StudyDatasetDialog(QDialog):
    def __init__(self, project, batch_size, caption_policy, *, overrides=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Study Dataset")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(1060, 740)
        self.selected_entry_id = None
        self.report = None
        self._jobs = {}
        self._closed = False
        self._provider = ThumbnailIconProvider(self)

        layout = QVBoxLayout(self)
        self.summary = QLabel("Reading draft captions…")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Resolution"))
        self.scope_box = QComboBox()
        self.scope_box.addItem("All buckets", None)
        controls.addWidget(self.scope_box)
        controls.addSpacing(12)
        controls.addWidget(QLabel("Preview caption mode"))
        self.mode_box = QComboBox()
        for key, label in LABELS.items():
            self.mode_box.addItem(label, key)
        self.mode_box.setCurrentIndex(self.mode_box.findData(caption_policy))
        controls.addWidget(self.mode_box)
        controls.addStretch()
        layout.addLayout(controls)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._bucket_page(), "Resolution Buckets")
        self.tabs.addTab(self._frequency_page(), "Caption Frequency")
        self.tabs.addTab(self._copies_page(), "Image Copies")
        self.tabs.setEnabled(False)
        layout.addWidget(self.tabs, 1)
        footer = QHBoxLayout()
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        footer.addWidget(self.status, 1)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setTextVisible(False)
        self.busy.setMaximumWidth(100)
        footer.addWidget(self.busy)
        self.show_button = QPushButton("Show in Dataset")
        self.show_button.setEnabled(False)
        self.show_button.clicked.connect(self._show_entry)
        footer.addWidget(self.show_button)
        self.close_button = QPushButton("Cancel")
        self.close_button.clicked.connect(self.reject)
        footer.addWidget(self.close_button)
        for button in (self.show_button, self.close_button):
            button.setAutoDefault(False)
        layout.addLayout(footer)
        self._debounce = QTimer(self)
        self._debounce.setInterval(180)
        self._debounce.setSingleShot(True)
        self._debounce.timeout.connect(self._refresh)
        self.search.textChanged.connect(self._search_changed)
        self.scope_box.currentIndexChanged.connect(self._scope_changed)
        self.mode_box.currentIndexChanged.connect(self._refresh)
        self.tabs.currentChanged.connect(self._refresh)
        self.pass_box.currentIndexChanged.connect(self._refresh)
        self.expected.valueChanged.connect(self._filter_groups)
        self.copy_filter.currentIndexChanged.connect(self._filter_groups)
        self.finished.connect(self._stop)
        self._groups = ()
        self._start("build", lambda cancel: build_study(project, batch_size, overrides=overrides, cancelled=cancel))

    def _bucket_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.bucket_table = _Table(
            ("Resolution", "Image entries", "Draft share", "Distribution", "Distinct images", "Micro-batches"),
            lambda b: (_resolution(b.size), f"{b.entries:,}", f"{b.percent:.1f}%", "",
                       f"{b.distinct:,}", f"{b.batches:,}"))
        self.bucket_table.setItemDelegateForColumn(3, _ShareDelegate(self.bucket_table))
        self.bucket_table.model_data.header_tips[2] = "Bucket entries as a percentage of every image entry in the full draft."
        self.bucket_table.model_data.header_tips[5] = "Batches of this resolution in one complete pass, including any partial batch."
        self.bucket_table.setToolTip("Select a resolution to filter the report. Choose All buckets to clear the filter.")
        self.bucket_table.selectionModel().currentRowChanged.connect(self._bucket_selected)
        issues = QWidget()
        box = QVBoxLayout(issues)
        box.setContentsMargins(0, 0, 0, 0)
        self.issue_title = QLabel("Caption issues")
        box.addWidget(self.issue_title)
        self.issue_table = _Table(("Draft image", "Caption issue"), lambda r: (r[0].image, r[1]))
        self.issue_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.issue_table.setColumnWidth(0, 180)
        self.issue_table.selectionModel().currentRowChanged.connect(self._navigation_changed)
        box.addWidget(self.issue_table)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.bucket_table)
        split.addWidget(issues)
        split.setSizes([340, 180])
        layout.addWidget(split)
        return page

    def _frequency_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        controls = QHBoxLayout()
        self.pass_box = QComboBox()
        self.pass_box.addItem("Description pass", "description")
        self.pass_box.addItem("Tags pass", "tags")
        self.pass_box.setAccessibleName("Alternate caption pass")
        controls.addWidget(self.pass_box)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setAccessibleName("Search caption frequency")
        controls.addWidget(self.search, 1)
        layout.addLayout(controls)
        self.frequency_table = _Table(
            ("Tag or phrase", "Occurrences", "Description hits", "Tag hits", "Image entries", "Coverage", "Distinct images"),
            lambda f: (f.text, str(f.description + f.tags), str(f.description), str(f.tags),
                       str(f.entries), f"{f.percent:.1f}%", str(f.distinct)))
        self.frequency_table.fit_headers(range(1, 7))
        self.frequency_table.selectionModel().currentRowChanged.connect(self._frequency_selected)
        self.match_table = _Table(
            ("Matching image", "Description", "Tags"), lambda m: _member_values(m.row),
            entry=lambda m: m.row, provider=self._provider, caption_columns=(1, 2),
            spans=lambda m, col: m.description_spans if col == 1 else m.tag_spans if col == 2 else ())
        self.match_table.selectionModel().currentRowChanged.connect(self._navigation_changed)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.frequency_table)
        split.addWidget(self.match_table)
        split.setSizes([265, 235])
        layout.addWidget(split)
        return page

    def _copies_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Expected copies per image"))
        self.expected = QSpinBox()
        self.expected.setRange(0, 2_000_000_000)
        self.expected.setSpecialValueText("Any")
        controls.addWidget(self.expected)
        self.copy_filter = QComboBox()
        for label, key in (("All groups", "all"), ("Needs attention", "attention"), ("Below target", "below"),
                           ("Above target", "above"), ("Repeated or missing captions", "variants")):
            self.copy_filter.addItem(label, key)
        self.copy_filter.setAccessibleName("Show copy groups")
        controls.addWidget(self.copy_filter)
        controls.addStretch()
        layout.addLayout(controls)
        self.group_table = _Table(
            ("First image", "Copies", "Distinct descriptions", "Distinct tag lists", "Mode variants", "Review"),
            lambda g: (g.rows[0].image, str(len(g.rows)), str(g.descriptions), str(g.tag_lists), str(g.variants),
                       _copy_status(g, self.expected.value())))
        self.group_table.fit_headers(range(1, 5))
        self.group_table.model_data.header_tips[0] = "Images in each group share the same prepared PNG fingerprint."
        self.group_table.model_data.header_tips[4] = (
            "Distinct complete captions for the previewed mode. Both counts distinct Description and Tags pairs. "
            "Alternate shows the smaller of the distinct Description and Tags counts across its two passes.")
        self.group_table.selectionModel().currentRowChanged.connect(self._group_selected)
        self.member_table = _Table(("Image copy", "Description", "Tags"), _member_values,
                                   entry=lambda row: row, provider=self._provider, caption_columns=(1, 2))
        self.member_table.selectionModel().currentRowChanged.connect(self._navigation_changed)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.group_table)
        split.addWidget(self.member_table)
        split.setSizes([265, 235])
        layout.addWidget(split)
        return page

    def _stop(self, *_):
        self._closed = True
        self._debounce.stop()
        for cancel in self._jobs.values():
            cancel.set()
        self._jobs.clear()

    def _cancel(self, *lanes):
        for lane in lanes:
            cancel = self._jobs.pop(lane, None)
            if cancel is not None:
                cancel.set()

    def _start(self, lane, function):
        self._cancel(lane)
        cancel = Event()
        self._jobs[lane] = cancel
        job = _Job(lane, cancel, function)
        job.result.ready.connect(self._complete, Qt.ConnectionType.QueuedConnection)
        self.busy.show()
        self.close_button.setText("Cancel and Close")
        QThreadPool.globalInstance().start(job)

    @Slot(str, object, object, str)
    def _complete(self, lane, cancel, value, error):
        if self._closed or self._jobs.get(lane) is not cancel:
            return
        del self._jobs[lane]
        if error:
            self.status.setText(f"Could not finish this study. {error}")
            if lane == "build":
                self.summary.setText("Draft study unavailable")
        elif lane == "build":
            self.report = value
            self.summary.setText(
                f"Full draft   ·   {len(value.buckets):,} occupied buckets   ·   {len(value.rows):,} image entries   ·   "
                f"{value.distinct_count:,} distinct prepared images   ·   "
                f"{sum(b.batches for b in value.buckets):,} micro-batches per full pass at batch size {value.batch_size}")
            for b in value.buckets:
                self.scope_box.addItem(_resolution(b.size), b.size)
            self.bucket_table.replace(value.buckets)
            self.tabs.setEnabled(True)
            self._refresh()
        elif lane == "issues":
            self.issue_title.setText(f"Caption issues · {len(value):,}")
            self.issue_table.replace(value)
            self.status.setText("Select an issue to open its image in the Dataset tab." if value
                                else "No missing sections, caption read errors, or recorded import issues.")
        elif lane == "frequency":
            self.frequency_table.replace(value, first=True)
            if not value:
                self.status.setText("No matching tags or phrases in this scope.")
        elif lane == "matches":
            self.match_table.replace(value, first=True)
            self.status.setText(f"{len(value):,} matching image entries")
        elif lane == "copies":
            self._groups = value
            self._filter_groups()
        self.busy.setVisible(bool(self._jobs))
        self.close_button.setText("Cancel and Close" if self._jobs else "Close")
        self._navigation_changed()

    def _section(self):
        policy = self.mode_box.currentData()
        return self.pass_box.currentData() if policy == "alternate" else policy

    def _bucket_selected(self, index, _previous):
        if index.isValid():
            chosen = self.bucket_table.current_record().size
            for i in range(1, self.scope_box.count()):
                if self.scope_box.itemData(i) == chosen:
                    self.scope_box.setCurrentIndex(i)
                    break

    def _scope_changed(self):
        index = self.scope_box.currentIndex() - 1
        if index < 0:
            self.bucket_table.setCurrentIndex(QModelIndex())
            self.bucket_table.clearSelection()
        elif self.bucket_table.currentIndex().row() != index:
            self.bucket_table.selectRow(index)
        self._refresh()

    def _search_changed(self):
        self._cancel("frequency", "matches")
        self.frequency_table.replace(())
        self.match_table.replace(())
        self._navigation_changed()
        self._debounce.start()

    def _refresh(self, *_):
        if self.report is None or self._closed:
            return
        self._debounce.stop()
        self._cancel("issues", "frequency", "matches", "copies")
        report = self.report
        size = self.scope_box.currentData()
        policy = self.mode_box.currentData()
        page = self.tabs.currentIndex()
        self.status.setText("Reading results…")
        if page == 0:
            self.issue_table.replace(())
            self.issue_title.setText("Caption issues")
            self._start("issues", lambda cancel: report.issues(policy, size, cancelled=cancel))
        elif page == 1:
            section = self._section()
            self.pass_box.setVisible(policy == "alternate")
            hints = {"description": "Find a whole-word description phrase…",
                     "tags": "Find an exact tag…", "both": "Find an exact tag or a whole-word description phrase…"}
            self.search.setPlaceholderText(hints[section])
            self.search.setToolTip("Leave the search empty to browse tags or recurring two- and three-word "
                                   "description phrases for this mode. Type a phrase of any length to count it.")
            self.frequency_table.setColumnHidden(2, section != "both")
            self.frequency_table.setColumnHidden(3, section != "both")
            self.match_table.setColumnHidden(1, section == "tags")
            self.match_table.setColumnHidden(2, section == "description")
            self.frequency_table.replace(())
            self.match_table.replace(())
            query = self.search.text()
            self._start("frequency", lambda cancel: report.frequencies(section, query, size, cancelled=cancel))
        else:
            self._groups = ()
            self.group_table.replace(())
            self.member_table.replace(())
            self._start("copies", lambda cancel: report.copy_groups(policy, size, cancelled=cancel))
        self._navigation_changed()

    def _frequency_selected(self, *_):
        self._cancel("matches")
        self.match_table.replace(())
        frequency = self.frequency_table.current_record()
        if frequency is None:
            return
        report, section, size = self.report, self._section(), self.scope_box.currentData()
        self._start("matches", lambda cancel: report.matches(section, frequency.text, size, cancelled=cancel))

    def _filter_groups(self, *_):
        target = self.expected.value()
        for key in ("below", "above"):
            self.copy_filter.model().item(self.copy_filter.findData(key)).setEnabled(bool(target))
        choice = self.copy_filter.currentData()
        if not target and choice in ("below", "above"):
            self.copy_filter.setCurrentIndex(0)
            return
        if self.tabs.currentIndex() != 2 or "copies" in self._jobs:
            return
        groups = self._groups
        if choice != "all":
            def include(group):
                count = len(group.rows)
                if choice == "below":
                    return count < target
                if choice == "above":
                    return count > target
                return group.variants < count or (choice == "attention" and target and count != target)
            groups = [g for g in groups if include(g)]
        self.member_table.replace(())
        self.group_table.replace(groups, first=True)
        self.status.setText(f"{len(groups):,} of {len(self._groups):,} exact image groups")
        self._navigation_changed()

    def _group_selected(self, *_):
        group = self.group_table.current_record()
        self.member_table.replace(group.rows if group else (), first=True)

    def _selected_row(self):
        page = self.tabs.currentIndex()
        if page == 0:
            issue = self.issue_table.current_record()
            return issue[0] if issue else None
        if page == 1:
            match = self.match_table.current_record()
            return match.row if match else None
        return self.member_table.current_record()

    def _navigation_changed(self, *_):
        self.show_button.setEnabled(self._selected_row() is not None)

    def _show_entry(self):
        row = self._selected_row()
        if row is not None:
            self.selected_entry_id = row.id
            self.accept()
