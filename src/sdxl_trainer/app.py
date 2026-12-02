"""Native, offline desktop UI. GPU workloads live in separate managed processes."""
from __future__ import annotations

from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import asdict, fields, replace
import json
import os
from pathlib import Path
import signal
import shutil
import sys
import uuid

from PySide6.QtCore import Qt, QItemSelectionModel, QLockFile, QPoint, QProcess, QProcessEnvironment, QSignalBlocker, QSize, QTimer
from PySide6.QtGui import QIcon, QImageReader, QKeySequence, QPixmap, QCloseEvent, QShortcut, QTextCursor
from PySide6.QtWidgets import (
    QApplication, QAbstractItemView, QCheckBox, QComboBox, QDialog, QGridLayout,
    QFileDialog, QFormLayout, QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSplitter, QStackedWidget,
    QTabBar, QTabWidget, QTextBrowser, QVBoxLayout, QWidget,
)

from . import __version__, file_dialogs
from .captioning import CaptionConfig, CaptionServer, append_generated_text
from .caption_policy import CaptionDocument, check_caption_body
from .caption_suggestions import ProjectSuggestions, SuggestingCaptionEditor
from .tokens import TokenCounter
from .crop_review import CropReviewDialog
from .dataset import CaptionTrimRequired, DatasetProject, validate_project_name
from .crop_sessions import (
    create_session, crop_from_row, has_remaining, import_approved, load_session, save_session, source_from_dict, source_to_dict,
)
from .image_preview import ImagePreview, ImageViewer
from .paths import atomic_json, config_dir, data_dir, load_settings, migrate_training_defaults, offline_environment, projects_dir
from .project_purge import preview_project_purge, purge_project
from .project_prompts import (
    PROMPT_KEYS, REFINE_PROMPT_KEYS, default_prompts, default_prompt_presets, load_project_caption_settings, migrate_legacy_prompts,
    save_project_caption_settings,
)
from .project_remove import remove_images
from .project_training import (
    SHARED_TRAINING_FIELDS, load_project_training_profiles, save_project_training_settings, saved_project_runs,
)
from .spelling import SpellChecker
from .study_dialog import StudyDatasetDialog
from .training.config import (
    DEFAULT_UNET_LEARNING_RATES, TrainingConfig, checkpoint_run_folder, fast_training_settings,
    has_checkpoint_metadata, preflight, run_checkpoints,
)
from .widgets import ConfigForm, PathField, Task
from .theme import FILE_DIALOG_OPTIONS, apply_theme


ROOT = Path(__file__).resolve().parent
CAPTION_PATH_FIELDS = ("server_executable", "model_path", "mmproj_path")
TRAINING_MODEL_FIELDS = ("model_path", "model_variant")
TOKENIZER_STARTUP_SECONDS = 60



def button(text, callback, primary=False):
    widget = QPushButton(text)
    if primary:
        widget.setObjectName("primary")
    widget.clicked.connect(callback)
    return widget


def note(text):
    label = QLabel(text)
    label.setObjectName("muted")
    label.setWordWrap(True)
    return label


def scroll(widget):
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(widget)
    return area


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = load_settings()
        if "training" in self.settings and migrate_training_defaults(self.settings):
            # Persist only the preferences migration before loading any project;
            # caption prompts and draft images do not participate in this save.
            atomic_json(config_dir() / "settings.json", self.settings)
        self._legacy_caption_project = self.settings.get("last_project", "")
        legacy = self.settings.get("caption", {})
        self._legacy_caption = dict(legacy) if isinstance(legacy, dict) else {}
        legacy_training = self.settings.get("training", {})
        self._legacy_training = dict(legacy_training) if isinstance(legacy_training, dict) else {}
        self._legacy_training_project = self.settings.get("last_project", "") if self._legacy_training else ""
        self.project = None
        self.entry_id = None
        self._caption_load_error = False
        self._caption_dirty = False
        self.task = None
        self.process = None
        self._completed_training = False
        self.token_process = None
        self._token_startup = None
        self.token_buffer = b""
        self.token_ready = False
        self.local_counter = None
        self.loaded_pixmap = QPixmap()
        self.checker = SpellChecker()
        self.spelling_status = (
            "Spelling: English (offline). Right-click an underlined word for suggestions."
            if self.checker.available else f"Spelling unavailable: {self.checker.reason}"
        )
        self.setWindowTitle("SDXL-Trainer")
        self.setWindowIcon(QIcon(str(ROOT / "assets/sdxl-trainer.svg")))
        self.resize(1320, 900)
        self.setMinimumSize(420, 320)
        apply_theme(QApplication.instance())
        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        self.content = QWidget()
        horizontal = QHBoxLayout(self.content)
        horizontal.setContentsMargins(0, 0, 0, 0)
        sidebar = self.sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(218)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(18, 26, 18, 20)
        logo = QLabel()
        logo.setPixmap(QIcon(str(ROOT / "assets/sdxl-trainer.svg")).pixmap(52, 52))
        side.addWidget(logo)
        brand = QLabel("SDXL-Trainer")
        brand.setObjectName("brand")
        side.addWidget(brand)
        side.addWidget(note("Your images. Your machine."))
        side.addSpacing(25)
        self.navigation = QListWidget()
        self.navigation.setObjectName("navigation")
        self.navigation.addItems(["01   Dataset", "02   Caption settings", "03   Training", "04   Checkpoint export", "05   Models & runtime", "06   Offline wiki"])
        side.addWidget(self.navigation, 1)
        side.addWidget(note(f"v{__version__} · Local workspace\nNo telemetry · No cloud training"))
        self.pages = QStackedWidget()
        horizontal.addWidget(sidebar)
        horizontal.addWidget(self.pages, 1)
        self.compact_navigation = QComboBox()
        self.compact_navigation.setAccessibleName("Application page")
        for row in range(self.navigation.count()):
            self.compact_navigation.addItem(self.navigation.item(row).text())
        self.compact_navigation.currentIndexChanged.connect(self.navigation.setCurrentRow)
        self.navigation.currentRowChanged.connect(self.compact_navigation.setCurrentIndex)
        outer.addWidget(self.compact_navigation)
        self.compact_navigation.hide()
        self.build_dataset()
        self.build_caption_settings()
        self.build_training()
        self.build_export()
        self.build_models()
        self.build_wiki()
        self.navigation.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.navigation.currentRowChanged.connect(self._queue_thumbnail_load)
        self.navigation.setCurrentRow(0)
        outer.addWidget(self.content, 1)
        bottom = QHBoxLayout()
        bottom.setContentsMargins(18, 6, 18, 10)
        self.status = note("Ready. Create or open a dataset project to begin.")
        self.activity = QProgressBar()
        self.activity.setTextVisible(False)
        self.activity.setFixedWidth(150)
        self.activity.setRange(0, 1)
        self.activity.setValue(0)
        self.cancel_button = button("Cancel Task", self.cancel_task)
        self.cancel_button.setEnabled(False)
        bottom.addWidget(self.status, 1)
        bottom.addWidget(self.activity)
        bottom.addWidget(self.cancel_button)
        outer.addLayout(bottom)
        self.setCentralWidget(central)
        self.caption_timer = QTimer(self)
        self.caption_timer.setSingleShot(True)
        self.caption_timer.setInterval(450)
        self.caption_timer.timeout.connect(self.save_caption)
        self.caption.textChanged.connect(self.caption_changed)
        self.tags_caption.textChanged.connect(self.caption_changed)
        self.model_field.changed.connect(self.model_changed)
        self.runtime.changed.connect(self.model_changed)
        self.sync_caption_lock()
        if self.settings.get("last_project"):
            try:
                self.set_project(DatasetProject.open(self.settings["last_project"]))
            except (OSError, ValueError):
                pass

    def page(self, title, subtitle):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 25, 28, 20)
        label = QLabel(title)
        label.setObjectName("title")
        layout.addWidget(label)
        layout.addWidget(note(subtitle))
        layout.addSpacing(12)
        # Keep the page at a usable size inside a smaller tile. Shrinking a
        # splitter below its children's minima makes Qt overlap its controls.
        layout.setSizeConstraint(QVBoxLayout.SizeConstraint.SetMinimumSize)
        viewport = scroll(page)
        viewport.setFrameShape(QFrame.Shape.NoFrame)
        self.pages.addWidget(viewport)
        return viewport, layout

    def build_dataset(self):
        page, layout = self.page(
            "Build a dataset", "Import and crop, describe and tag, study, then, finalize a snapshot of the dataset."
        )
        row = QHBoxLayout()
        row.addWidget(button("New Project", self.new_project, True))
        row.addWidget(button("Open Project", self.open_project))
        self.purge_project_button = button("Fully Purge Project", self.purge_project)
        self.purge_project_button.setEnabled(False)
        self.purge_project_button.setToolTip("Permanently remove this project and everything inside its folder, after confirmation.")
        row.addWidget(self.purge_project_button)
        row.addStretch()
        layout.addLayout(row)

        options = QHBoxLayout()
        method_label = QLabel("Method:")
        self.fit = QComboBox()
        self.fit.addItem("Crop", "crop")
        self.fit.addItem("Pad", "pad")
        self.fit.setToolTip("Crop fills the SDXL bucket by trimming the edges. Pad keeps the whole image and fills the borders.")
        method_label.setBuddy(self.fit)
        options.addWidget(method_label)
        options.addWidget(self.fit)
        pad_label = QLabel("Pad Color:")
        pad_label.setObjectName("padColorLabel")
        self.background = QLineEdit("#000000")
        self.background.setObjectName("padColor")
        self.background.ensurePolished()
        self.background.setFixedWidth(self.background.fontMetrics().horizontalAdvance("#FFFFFF") + 24)
        self.background.setToolTip("Background color for padding and transparent pixels when using Pad.")
        pad_label.setBuddy(self.background)
        options.addWidget(pad_label)
        options.addWidget(self.background)

        def update_pad_color():
            enabled = self.fit.currentData() == "pad"
            pad_label.setEnabled(enabled)
            self.background.setEnabled(enabled)

        self.fit.currentIndexChanged.connect(update_pad_color)
        update_pad_color()
        self.recursive = QCheckBox("Include Sub-Folders")
        options.addWidget(self.recursive)
        self.allow_upscale = QCheckBox("Allow Up-Scaling")
        self.allow_upscale.setChecked(self.settings.get("allow_import_upscale", True) is not False)
        self.allow_upscale.setToolTip("Clear this to skip images that need enlarging to fit the selected crop or pad setting.")
        options.addWidget(self.allow_upscale)
        self.review_crops = QCheckBox("Review Crops")
        self.review_crops.setChecked(True)
        self.review_crops.setToolTip("Review manual crops and SDXL buckets before preparing the draft images.")
        options.addWidget(self.review_crops)
        options.addStretch()
        options.addWidget(button("Import Files", lambda: self.import_images(False)))
        options.addWidget(button("Import Folder", lambda: self.import_images(True)))
        layout.addLayout(options)
        project_row = QHBoxLayout()
        self.project_label = note("No project open · Original images are never modified")
        project_row.addWidget(self.project_label, 1)
        self.resume_crops_button = button("Resume Crops", self.resume_crop_review)
        self.resume_crops_button.setToolTip("Continue this project's saved crop review without importing the folder again.")
        self.resume_crops_button.setEnabled(False)
        project_row.addWidget(self.resume_crops_button)
        layout.addLayout(project_row)
        splitter = QSplitter()
        self.images = QListWidget()
        self.images.setIconSize(QSize(74, 74))
        self.images.setUniformItemSizes(True)
        self._thumbnail_ids = set()
        self.thumbnail_timer = QTimer(self)
        self.thumbnail_timer.setSingleShot(True)
        self.thumbnail_timer.timeout.connect(self._load_visible_thumbnails)
        self.images.verticalScrollBar().valueChanged.connect(self._queue_thumbnail_load)
        self.images.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.images.setToolTip("Use Ctrl or Shift to select multiple images for caption edits or removal.")
        self.images.currentRowChanged.connect(self.select_image)
        splitter.addWidget(self.images)
        right = QWidget()
        panel = QVBoxLayout(right)
        panel.setContentsMargins(12, 0, 0, 0)
        self.preview = ImagePreview()
        self.preview.clicked.connect(self.enlarge_preview)
        canvas = QGridLayout()
        canvas.setContentsMargins(0, 0, 0, 0)
        canvas.addWidget(self.preview, 0, 0)
        overlay = QWidget()
        overlay.setObjectName("previewActions")
        overlay_layout = QVBoxLayout(overlay)
        overlay_layout.setContentsMargins(4, 4, 4, 4)
        self.remove_images_button = button("Remove Image(s)", self.remove_selected_images)
        self.remove_images_button.setToolTip("Remove the selected draft images and their captions.")
        self.recrop_button = button("Re-Crop Image(s)", self.recrop_selected_image)
        self.recrop_button.setToolTip("Review crops for the selected unlocked images. Each image keeps its draft caption.")
        overlay_layout.addWidget(self.remove_images_button)
        overlay_layout.addWidget(self.recrop_button)
        canvas.addWidget(overlay, 0, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        panel.addLayout(canvas, 1)
        self.image_info = note("RGB PNG · Metadata removed · 64-pixel bucket grid")
        panel.addWidget(self.image_info)

        controls = QHBoxLayout()
        self.caption_view = QTabBar()
        for label in ("Description", "Tags"):
            self.caption_view.addTab(label)
        self.caption_view.setAccessibleName("Caption section")
        controls.addWidget(self.caption_view)
        self.caption_workflow = QComboBox()
        self.caption_workflow.setAccessibleName("Caption tools")
        self.caption_workflow.addItem("Generate:Description/Tags", "generate")
        self.caption_workflow.addItem("Manual:Description/Tags", "manual")
        controls.addWidget(self.caption_workflow)
        controls.addStretch()
        self.typing_suggestions = QCheckBox("Typing Suggestions")
        self.typing_suggestions.setChecked(self.settings.get("typing_suggestions", True) is not False)
        self.typing_suggestions.setToolTip(
            "Suggest tags and phrases from the open project. Tab accepts, Alt+Up/Down selects, and Esc dismisses."
        )
        controls.addWidget(self.typing_suggestions)
        self.caption_lock = QCheckBox("Lock Editing")
        self.caption_lock.setObjectName("captionLock")
        self.caption_lock.setToolTip("Lock all selected image captions (Ctrl+L) or unlock them (Ctrl+U). "
                                     "A dash indicates a mix of locked and unlocked images.")
        self.caption_lock.clicked.connect(self.set_current_caption_locked)
        controls.addWidget(self.caption_lock)
        panel.addLayout(controls)
        self.caption_suggestions = ProjectSuggestions(self, enabled=self.typing_suggestions.isChecked())
        self.typing_suggestions.toggled.connect(self.toggle_typing_suggestions)
        self.caption = SuggestingCaptionEditor(self.checker, self.caption_suggestions)
        self.caption.setPlaceholderText("Describe the image here, edits are saved automatically.")
        self.tags_caption = SuggestingCaptionEditor(self.checker, self.caption_suggestions)
        self.tags_caption.setPlaceholderText("Tag the image here, edits are saved automatically.")
        self.caption_tabs = QStackedWidget()
        for editor in (self.caption, self.tags_caption):
            self.caption_tabs.addWidget(editor)
            editor.limit_notice.connect(lambda message: self.status.setText(message))
        self.caption_view.currentChanged.connect(self.caption_tabs.setCurrentIndex)
        self.caption_tabs.currentChanged.connect(self.caption_view.setCurrentIndex)
        panel.addWidget(self.caption_tabs)
        self.tokens_label = note("Select a base model in Training for exact counts")
        caption_actions = QHBoxLayout()
        caption_actions.addWidget(self.tokens_label, 1)
        self.trim_button = button("Trim:Description/Tags", self.trim_selected_captions)
        self.trim_button.setToolTip("Trim both sections of selected unlocked images to 77 tokens (Ctrl+T).")
        caption_actions.addWidget(self.trim_button)
        panel.addLayout(caption_actions)

        for keys, callback in (
            ("Ctrl+T", self.trim_selected_captions),
            ("Ctrl+L", lambda: self.set_current_caption_locked(True)),
            ("Ctrl+U", lambda: self.set_current_caption_locked(False)),
            ("Alt+D", lambda: self.focus_caption_section(0)),
            ("Alt+T", lambda: self.focus_caption_section(1)),
        ):
            shortcut = QShortcut(QKeySequence(keys), page)
            shortcut.activated.connect(callback)
        self.caption_view.setTabToolTip(0, "Edit Description (Alt+D)")
        self.caption_view.setTabToolTip(1, "Edit Tags (Alt+T)")

        self.generate_tools = QWidget()
        generate = QVBoxLayout(self.generate_tools)
        generate.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.gen_description_button = button("Gen-Description", lambda: self.auto_caption(False, target="description"))
        self.gen_tags_button = button("Gen-Tags", lambda: self.auto_caption(False, target="tags"))
        self.gen_both_button = button("Gen-Both", lambda: self.auto_caption(False, target="both"))
        self.gen_append_button = button("Gen-Append", lambda: self.auto_caption(False, append=True))
        for control, target in ((self.gen_description_button, "Description"), (self.gen_tags_button, "Tags"),
                                (self.gen_both_button, "Description and Tags")):
            control.setToolTip(f"Generate and replace {target} for the selected unlocked images.")
            row.addWidget(control)
        self.gen_append_button.setToolTip("Append to the visible section of the selected images, separated by a comma.")
        row.addWidget(self.gen_append_button)
        row.addStretch()
        generate.addLayout(row)
        row = QHBoxLayout()
        self.refine_captions_button = button("Refine", lambda: self.auto_caption(False, refine=True))
        self.clear_captions_button = button("Clear", self.clear_selected_captions)
        self.caption_all_empty_button = button("Fill Empty Sections", lambda: self.auto_caption(True, target="both"))
        self.caption_all_empty_button.setToolTip("Generate missing Description and Tags across all unlocked draft images.")
        for control in (self.refine_captions_button, self.clear_captions_button, self.caption_all_empty_button):
            row.addWidget(control)
        row.addStretch()
        generate.addLayout(row)
        panel.addWidget(self.generate_tools)

        self.manual_tools = QWidget()
        manual = QVBoxLayout(self.manual_tools)
        manual.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.bulk_operation = QComboBox()
        self.bulk_operation.setAccessibleName("Bulk caption operation")
        for label, key in (("Append", "append"), ("Prepend", "prepend"),
                           ("Fill empty", "empty"), ("Clear", "clear")):
            self.bulk_operation.addItem(label, key)
        row.addWidget(self.bulk_operation)
        self.bulk_apply = button("Apply", self.bulk_caption)
        row.addWidget(self.bulk_apply)
        row.addStretch()
        manual.addLayout(row)
        self.bulk_inputs = QStackedWidget()
        self.bulk_inputs.setMinimumHeight(38)
        self.bulk_inputs.setMaximumHeight(66)
        for section in ("Description", "Tags"):
            editor = SuggestingCaptionEditor(self.checker, self.caption_suggestions)
            editor.setMinimumHeight(0)
            editor.setAccessibleName(f"Bulk {section}")
            editor.setPlaceholderText(f"Text to apply to the bulk selection for {section}...")
            editor.limit_notice.connect(lambda message: self.status.setText(message))
            editor.textChanged.connect(self.update_bulk_controls)
            self.bulk_inputs.addWidget(editor)
        manual.addWidget(self.bulk_inputs)
        panel.addWidget(self.manual_tools)
        self.manual_tools.hide()

        actions = QHBoxLayout()
        actions.addWidget(note(self.spelling_status), 1)
        self.study_button = button("Study Dataset", self.study_dataset)
        self.study_button.setToolTip("Review resolution buckets, caption frequency, and image copies in this draft.")
        self.study_button.setEnabled(False)
        actions.addWidget(self.study_button)
        actions.addWidget(button("Finalize Dataset", self.finalize, True))
        panel.addLayout(actions)
        self.caption_workflow.currentIndexChanged.connect(self.update_caption_workflow)
        self.caption_tabs.currentChanged.connect(self.bulk_inputs.setCurrentIndex)
        self.caption_tabs.currentChanged.connect(self.update_caption_workflow)
        self.bulk_operation.currentIndexChanged.connect(self.update_bulk_controls)
        self.images.itemSelectionChanged.connect(self.update_clear_captions_button)
        self.update_clear_captions_button()
        splitter.addWidget(right)
        splitter.setSizes([250, 750])
        layout.addWidget(splitter, 1)

    def build_caption_settings(self):
        _, layout = self.page("Caption settings", "Qwen3.5-9B GGUF + matching vision projector. The managed server unloads after captioning to release VRAM.")
        config = CaptionConfig()
        bundled = Path("/opt/sdxl-trainer/runtime/llama/llama-server")
        development = ROOT.parents[1] / "build/llama-runtime/llama-server"
        if bundled.is_file() or development.is_file():
            config.server_executable = str(bundled if bundled.is_file() else development)
        self._caption_defaults = asdict(config)
        self._prompt_presets = default_prompt_presets()
        self._prompt_preset = "description"
        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Prompt preset"))
        self.prompt_preset = QComboBox()
        for key, label in (("description", "Description"), ("tags", "Tags")):
            self.prompt_preset.addItem(label, key)
        self.prompt_preset.setEnabled(False)
        self.prompt_preset.currentIndexChanged.connect(self.change_prompt_preset)
        preset_row.addWidget(self.prompt_preset, 1)
        layout.addLayout(preset_row)
        self.caption_form = ConfigForm(config, spell_checker=self.checker)
        self.caption_form.setEnabled(False)
        self.prompt_timer = QTimer(self)
        self.prompt_timer.setSingleShot(True)
        self.prompt_timer.setInterval(450)
        self.prompt_timer.timeout.connect(self.save_project_caption_form)
        for name in PROMPT_KEYS:
            control = self.caption_form.controls[name]
            control.textChanged.connect(self.prompt_timer.start)
        self.caption_form.controls["trim_generated_captions"].toggled.connect(lambda: self.prompt_timer.start())
        layout.addWidget(scroll(self.caption_form), 1)
        layout.addWidget(note(self.spelling_status))
        prompt_actions = QHBoxLayout()
        self.reset_system_prompt = button("Reset System Prompt", lambda: self.reset_project_prompt("system_prompt"))
        self.reset_user_prompt = button("Reset User Prompt", lambda: self.reset_project_prompt("user_prompt"))
        self.reset_all_caption_settings_button = button("Reset All Caption Settings", self.reset_all_caption_settings)
        self.reset_all_caption_settings_button.setToolTip(
            "Restore both prompt presets and generation controls. Shared model paths are kept."
        )
        for reset in (self.reset_system_prompt, self.reset_user_prompt, self.reset_all_caption_settings_button):
            reset.setEnabled(False)
            prompt_actions.addWidget(reset)
        prompt_actions.addStretch()
        layout.addLayout(prompt_actions)
        refine_actions = QHBoxLayout()
        self.reset_refine_system_prompt = button("Reset Refine System Prompt", lambda: self.reset_project_prompt("refine_system_prompt"))
        self.reset_refine_user_prompt = button("Reset Refine User Prompt", lambda: self.reset_project_prompt("refine_user_prompt"))
        self.reset_refine_prompts_button = button("Reset Both Refine Prompts", self.reset_refine_prompts)
        self.reset_refine_prompts_button.setToolTip("Restore only the two Refine prompts for this project.")
        for reset in (self.reset_refine_system_prompt, self.reset_refine_user_prompt, self.reset_refine_prompts_button):
            reset.setEnabled(False)
            refine_actions.addWidget(reset)
        refine_actions.addStretch()
        layout.addLayout(refine_actions)
        layout.addWidget(note("Open or create a project to edit its caption settings. Configure shared model paths in Models & runtime."))
        self.save_caption_settings_button = button("Save Caption Settings", self.save_caption_settings, True)
        self.save_caption_settings_button.setEnabled(False)
        layout.addWidget(self.save_caption_settings_button)

    def build_training(self):
        training_page, layout = self.page("Train SDXL", "Only finalized datasets can train. Every control below is passed to the training worker; hover for its explanation.")
        tabs = QTabWidget()
        self.training_forms = []
        config = TrainingConfig()
        self._training_defaults = config.to_dict()
        self._suggested_branch_outputs = {}
        initial_values = self._legacy_training | self._saved_training_model()
        groups = list(dict.fromkeys(f.metadata.get("group", "Training") for f in fields(config)))
        for group in groups:
            names = [f.name for f in fields(config) if f.metadata.get("group", "Training") == group]
            form = ConfigForm(config, names)
            form.set_values(initial_values)
            if group == "Files":
                self.project_dataset_button = button("Choose Project Dataset", self.choose_project_dataset)
                self.project_dataset_button.setEnabled(False)
                self.project_dataset_button.setToolTip("Choose one bucket or all aspect ratios from an export revision.")
                form.controls["dataset_path"].layout().addWidget(self.project_dataset_button)
                self.checkpoint_step = QComboBox()
                self.checkpoint_step.setToolTip("Choose a completed step from the selected run.")
                self._checkpoint_form_layout = form.layout()
                self.saved_runs = QComboBox()
                self.saved_runs.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                self.saved_runs.setMinimumContentsLength(24)
                self.saved_runs.setToolTip("Choose a project run to load its latest checkpoint. Use Browse for other runs.")
                resume_row, _ = self._checkpoint_form_layout.getWidgetPosition(form.controls["resume_from"])
                self._checkpoint_form_layout.insertRow(resume_row, "Saved runs", self.saved_runs)
                self._checkpoint_form_layout.addRow("Checkpoint step", self.checkpoint_step)
                self._checkpoint_form_layout.setRowVisible(self.saved_runs, False)
                self._checkpoint_form_layout.setRowVisible(self.checkpoint_step, False)
            tabs.addTab(scroll(form), group)
            self.training_forms.append(form)
        self.training_controls = {name: widget for form in self.training_forms for name, widget in form.controls.items()}
        self._training_mode = self.training_controls["mode"].currentText()
        self._training_mode_profiles = {}
        self.training_controls["mode"].currentTextChanged.connect(self.training_mode_changed)
        resume = self.training_controls["resume_from"]
        self._committed_resume = resume.value()
        resume.changed.connect(self.track_resume_value)
        resume.path_selected.connect(self.load_resume_selection)
        resume.edit.editingFinished.connect(self.finish_resume_edit)
        self.saved_runs.activated.connect(self.select_saved_run)
        self.pages.currentChanged.connect(lambda index: self.refresh_saved_runs()
                                          if self.pages.widget(index) is training_page else None)
        self.checkpoint_step.currentIndexChanged.connect(self.select_checkpoint_step)
        output = self.training_controls["output_dir"]
        output.changed.connect(self.clear_suggested_branch_output)
        output.path_selected.connect(self.clear_suggested_branch_output)
        self.model_field = self.training_controls["model_path"]
        layout.addWidget(tabs, 1)
        layout.addWidget(note("VAE adaptation is experimental: reconstruction + KL + a frozen-base latent anchor. Review reconstructions before relying on it. Full training on 16 GB requires measured validation."))
        row = QHBoxLayout()
        row.addWidget(button("Load Recipe", self.load_recipe))
        row.addWidget(button("Save Recipe", self.save_recipe))
        self.fast_training_button = button("Fast Training Defaults", self.apply_fast_training_defaults)
        self.fast_training_button.setToolTip(
            "Apply the fast profile for the selected training method. LoRA uses fused GPU AdamW. "
            "Full fine-tuning uses paged 8-bit AdamW. Keep paths, learning rates, steps, and seed."
        )
        row.addWidget(self.fast_training_button)
        row.addStretch()
        self.reset_all_training_settings_button = button("Reset All Training Settings", self.reset_all_training_settings)
        self.reset_all_training_settings_button.setToolTip(
            "Choose LoRA or full fine-tune defaults. Keep the model, file variant, dataset, and output paths."
        )
        self.reset_all_training_settings_button.setEnabled(False)
        row.addWidget(self.reset_all_training_settings_button)
        self.save_training_settings_button = button("Save Training Settings", self.save_training_settings)
        self.save_training_settings_button.setEnabled(False)
        row.addWidget(self.save_training_settings_button)
        layout.addLayout(row)
        run_actions = QHBoxLayout()
        run_actions.addStretch()
        run_actions.addWidget(button("Check Configuration", self.check_training))
        self.start_training = button("Start Training", self.train, True)
        run_actions.addWidget(self.start_training)
        layout.addLayout(run_actions)
        self.training_progress = QProgressBar()
        self.training_progress.setTextVisible(False)
        self.training_progress.setRange(0, 100)
        self.training_progress.setValue(0)
        layout.addWidget(self.training_progress)
        self.gpu_status = note("GPU: waiting for training")
        self.gpu_status.setToolTip("Device-wide utilization and VRAM sampled locally by NVIDIA; other applications are included.")
        self.system_memory_status = note("System memory: waiting for training")
        self.system_memory_status.setToolTip("Available RAM and system swap include all processes. Worker swap is only the training worker process.")
        self.phase_status = note("Step timings will appear after an optimizer update.")
        self.phase_status.setToolTip("Wall-clock phase times can overlap asynchronous GPU work. CUDA stream intervals can include idle time.")
        layout.addWidget(self.gpu_status)
        layout.addWidget(self.system_memory_status)
        layout.addWidget(self.phase_status)
        self.logs = QPlainTextEdit()
        self.logs.setReadOnly(True)
        self.logs.setMaximumBlockCount(2500)
        self.logs.setMinimumHeight(130)
        self.logs.setMaximumHeight(220)
        layout.addWidget(self.logs)

    def build_export(self):
        _, layout = self.page("Export a checkpoint", "Training saves a complete merged Diffusers pipeline. Convert that result to a conventional SDXL safetensors checkpoint.")
        form = QFormLayout()
        self.export_model = PathField()
        self.export_output = PathField(kind="save")
        form.addRow("Trained Diffusers folder", self.export_model)
        form.addRow("Output .safetensors", self.export_output)
        layout.addLayout(form)
        layout.addWidget(note("The checkpoint includes UNet, both text encoders, and VAE. Export preserves component weight precision and requires disk space for the combined file. The original Diffusers result remains available."))
        layout.addWidget(button("Export Merged Checkpoint", self.export_checkpoint, True))
        layout.addStretch()

    def build_models(self):
        from .downloader import PRESETS
        _, layout = self.page("Models & runtime", "Internet is used only by the download actions on this page. Training, captioning, editing, and documentation work locally.")
        tabs = QTabWidget()
        model_page = QWidget()
        form = QVBoxLayout(model_page)
        self.preset = QComboBox()
        self.preset.addItems([p["name"] for p in PRESETS] + ["Custom Hugging Face repository"])
        self.repo = QLineEdit(PRESETS[0]["repo_id"])
        self.preset.currentIndexChanged.connect(lambda i: self.repo.setText(PRESETS[i]["repo_id"]) if i < len(PRESETS) else None)
        self.download_dir = PathField(self.settings.get("model_library", str(data_dir() / "models")))
        self.hf_token = QLineEdit()
        self.hf_token.setEchoMode(QLineEdit.EchoMode.Password)
        self.hf_token.setPlaceholderText("Optional token for gated models; held only in memory")
        fields_layout = QFormLayout()
        fields_layout.addRow("Preset", self.preset)
        fields_layout.addRow("Repository", self.repo)
        fields_layout.addRow("Model library", self.download_dir)
        fields_layout.addRow("Hugging Face token", self.hf_token)
        form.addLayout(fields_layout)
        form.addWidget(button("Connect && Inspect Repository", self.inspect_repository, True))
        self.remote_files = QListWidget()
        self.remote_files.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        form.addWidget(self.remote_files, 1)
        self.download_info = note("No connection has been made. Inspect to see file sizes and pin a repository revision.")
        form.addWidget(self.download_info)
        form.addWidget(button("Download Selected Files", self.download_selected, True))
        tabs.addTab(model_page, "Model downloads")
        runtime_page = QWidget()
        rt = QVBoxLayout(runtime_page)
        rt.addWidget(note("The GUI stays small by keeping PyTorch in a separate local Python environment. Select that environment's Python executable. The bundled llama.cpp server needs no separate installation."))
        selected_runtime = self.settings.get("runtime_python", sys.executable)
        managed_runtime = data_dir() / "runtime" / "bin" / "python"
        if selected_runtime in {"", sys.executable, "/usr/bin/python3"} and managed_runtime.is_file() and os.access(managed_runtime, os.X_OK):
            selected_runtime = str(managed_runtime)
        self.runtime = PathField(selected_runtime, kind="file")
        rtf = QFormLayout()
        rtf.addRow("Training Python", self.runtime)
        self.projects_location = PathField(self.settings.get("projects_dir", str(projects_dir())))
        self.projects_location.setToolTip("New named projects are created inside this folder. Existing projects and model files are not moved.")
        rtf.addRow("Projects folder", self.projects_location)
        rt.addLayout(rtf)
        rt.addWidget(note("Shared SDXL model for new projects"))
        self.shared_training_model = ConfigForm(TrainingConfig(), TRAINING_MODEL_FIELDS)
        self.shared_training_model.set_values(self._saved_training_model())
        rt.addWidget(self.shared_training_model)
        rt.addWidget(button("Inspect Runtime", self.diagnose, True))
        self.runtime_info = QPlainTextEdit()
        self.runtime_info.setReadOnly(True)
        rt.addWidget(self.runtime_info, 1)
        rt.addWidget(button("Save Settings", self.save_settings))
        tabs.addTab(runtime_page, "Local runtime")
        tabs.addTab(self.build_shared_caption_paths(), "Shared caption paths")
        layout.addWidget(tabs, 1)
        self.snapshot = None

    def _saved_training_model(self):
        saved = self.settings.get("shared_training_model", self._legacy_training)
        if not isinstance(saved, dict):
            saved = self._legacy_training
        return {name: saved[name] if isinstance(saved.get(name), str) else self._training_defaults[name]
                for name in TRAINING_MODEL_FIELDS}

    def build_shared_caption_paths(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(note("New projects start with these paths. Each project can save its own selections in Caption settings."))
        saved = self.settings.get("shared_caption_paths")
        legacy = not isinstance(saved, dict)
        if legacy:
            saved = self._legacy_caption
        paths = {name: saved[name] if isinstance(saved.get(name), str) else self._caption_defaults[name]
                 for name in CAPTION_PATH_FIELDS}
        engine = paths["server_executable"]
        bundled_engine = self._caption_defaults["server_executable"]
        if legacy and engine in {"", "llama-server"} and not shutil.which(engine) and Path(bundled_engine).is_file():
            paths["server_executable"] = bundled_engine

        labels = {"model_path": "Qwen model (GGUF)", "mmproj_path": "Vision projector (mmproj)",
                  "server_executable": "llama.cpp server"}
        form = QFormLayout()
        self.shared_caption_paths = {}
        for name, label in labels.items():
            field = PathField(paths[name], kind="file")
            self.shared_caption_paths[name] = field
            form.addRow(label, field)
        layout.addLayout(form)
        self.save_shared_caption_paths_button = button("Save Shared Caption Paths", self.save_shared_caption_paths, True)
        layout.addWidget(self.save_shared_caption_paths_button)
        layout.addStretch()
        return page

    def build_wiki(self):
        _, layout = self.page("Offline wiki", "A local guide to this application, from first import to checkpoint export.")
        splitter = QSplitter()
        self.wiki_topics = QListWidget()
        self.wiki_browser = QTextBrowser()
        self.wiki_browser.document().setDefaultStyleSheet("a { color: #a8bfff; } th { background-color: #29263c; } td, th { padding: 6px; }")
        self.wiki_browser.setOpenExternalLinks(False)
        self.wiki_browser.setOpenLinks(False)
        self.wiki_browser.anchorClicked.connect(self.wiki_link)
        self.wiki_files = sorted((ROOT / "wiki").glob("*.md"))
        for path in self.wiki_files:
            self.wiki_topics.addItem(path.stem.replace("-", " ").title())
        self.wiki_topics.currentRowChanged.connect(self.show_wiki)
        splitter.addWidget(self.wiki_topics)
        splitter.addWidget(self.wiki_browser)
        splitter.setSizes([210, 750])
        layout.addWidget(splitter, 1)
        if self.wiki_files:
            self.wiki_topics.setCurrentRow(0)

    def show_wiki(self, row):
        if 0 <= row < len(self.wiki_files):
            self.wiki_browser.setMarkdown(self.wiki_files[row].read_text(encoding="utf-8"))

    def wiki_link(self, url):
        path = ROOT / "wiki" / url.toString().split("#")[0]
        if path in self.wiki_files:
            self.wiki_topics.setCurrentRow(self.wiki_files.index(path))
        else:
            self.status.setText("External references are listed for attribution. The wiki does not open network links.")

    def error(self, message):
        self.status.setText(message[:180])
        QMessageBox.warning(self, "SDXL-Trainer", message)

    def save_settings(self):
        if not self.save_project_caption_form() or not self.save_project_training_form():
            return False
        try:
            self._save_app_settings(
                runtime_python=self.runtime.value(), projects_dir=self.projects_location.value(),
                model_library=self.download_dir.value(), allow_import_upscale=self.allow_upscale.isChecked(),
                last_project=str(self.project.root) if self.project else "",
                shared_caption_paths=self._shared_caption_path_values(),
                shared_training_model=self.shared_training_model.values(),
            )
        except (OSError, ValueError) as exc:
            self.error(f"Could not save application settings: {exc}")
            return False
        self.status.setText("Settings saved locally.")
        return True

    def _save_app_settings(self, **changes):
        settings = self.settings | changes
        if not self._legacy_caption_project:
            settings.pop("caption", None)
        if not self._legacy_training_project:
            settings.pop("training", None)
        atomic_json(config_dir() / "settings.json", settings)
        self.settings = settings

    def save_shared_caption_paths(self):
        try:
            self._save_app_settings(shared_caption_paths=self._shared_caption_path_values())
        except (OSError, ValueError) as exc:
            self.error(f"Could not save shared caption paths: {exc}")
            return False
        self.status.setText("Shared caption paths saved.")
        return True

    def save_caption_settings(self):
        if not self.project:
            return False
        if not self.save_project_caption_form():
            return False
        self.status.setText(f"Caption settings saved for {self.project.root.name}.")
        return True

    def save_project_caption_form(self):
        self.prompt_timer.stop()
        if not self.project:
            return True
        try:
            self._remember_prompt_preset()
            save_project_caption_settings(self.project, self.caption_form.values(), prompt_presets=self._prompt_presets)
            return True
        except Exception as exc:
            self.error(f"Could not save this project's caption settings: {exc}")
            return False

    def save_training_settings(self):
        if not self.project or not self.save_project_training_form():
            return False
        self.status.setText(f"Training settings saved for {self.project.root.name}.")
        return True

    def reset_all_training_settings(self):
        if not self.project:
            return
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Reset All Training Settings")
        dialog.setText("Choose the defaults to apply to this project.")
        dialog.setInformativeText(
            f"LoRA uses fused GPU AdamW and a {DEFAULT_UNET_LEARNING_RATES['lora']:.4f} UNet learning rate.\n"
            f"Full fine-tuning uses paged 8-bit AdamW and a {DEFAULT_UNET_LEARNING_RATES['full']:.6f} UNet learning rate.\n\n"
            "The chosen method's output is kept and its resume selection is cleared. "
            "The shared model and dataset and the other method's settings are kept."
        )
        lora = dialog.addButton("LoRA Defaults", QMessageBox.ButtonRole.AcceptRole)
        full = dialog.addButton("Full Fine-Tune Defaults", QMessageBox.ButtonRole.AcceptRole)
        cancel = dialog.addButton(QMessageBox.StandardButton.Cancel)
        dialog.setDefaultButton(cancel)
        dialog.setEscapeButton(cancel)
        dialog.exec()
        choice = dialog.clickedButton()
        modes = {lora: "lora", full: "full"}
        mode = modes.get(choice)
        dialog.deleteLater()
        if mode is None:
            return
        current = self.training_config().to_dict()
        profile = current if mode == self._training_mode else self._training_mode_profiles.get(mode, {})
        values = self._training_preset(mode) | self._shared_training_values(current)
        if "output_dir" in profile:
            values["output_dir"] = profile["output_dir"]
        self._suggested_branch_outputs.pop(mode, None)
        self._select_training_mode(mode, values)
        if "output_dir" not in profile:
            self._suggest_run()
        if self.save_project_training_form():
            label = "LoRA" if mode == "lora" else "Full fine-tune"
            self.status.setText(f"{label} defaults saved for {self.project.root.name}.")

    def save_project_training_form(self):
        if not self.project:
            return True
        try:
            save_project_training_settings(
                self.project, self.training_config(), mode_profiles=self._training_mode_profiles,
                suggested_branch_outputs=self._suggested_branch_outputs,
            )
            return True
        except (OSError, ValueError) as exc:
            self.error(f"Could not save this project's training settings: {exc}")
            return False

    def reset_project_prompt(self, name):
        if self.project and name in PROMPT_KEYS:
            self.caption_form.controls[name].setPlainText(default_prompts(self._prompt_preset)[name])

    def reset_refine_prompts(self):
        if not self.project:
            return
        defaults = default_prompts(self._prompt_preset)
        for name in REFINE_PROMPT_KEYS:
            self.caption_form.controls[name].setPlainText(defaults[name])
        if self.save_project_caption_form():
            self.status.setText(f"Refine prompts reset and saved for {self.project.root.name}.")

    def reset_all_caption_settings(self):
        if not self.project:
            return
        self._prompt_presets = default_prompt_presets()
        self._set_project_caption_form(self._caption_defaults | self._caption_path_values()
                                       | self._prompt_presets[self._prompt_preset], True)
        if self.save_project_caption_form():
            self.status.setText(f"Caption settings reset and saved for {self.project.root.name}.")

    def _remember_prompt_preset(self):
        self._prompt_presets[self._prompt_preset] = {
            key: self.caption_form.controls[key].toPlainText() for key in PROMPT_KEYS
        }

    def change_prompt_preset(self, *_):
        if not hasattr(self, "caption_form"):
            return
        self._remember_prompt_preset()
        self._prompt_preset = self.prompt_preset.currentData()
        for key, value in self._prompt_presets[self._prompt_preset].items():
            with QSignalBlocker(self.caption_form.controls[key]):
                self.caption_form.controls[key].setPlainText(value)
        if self.project:
            self.save_project_caption_form()

    def _caption_path_values(self):
        return {name: self.caption_form.controls[name].value() for name in CAPTION_PATH_FIELDS}

    def _shared_caption_path_values(self):
        return {name: field.value() for name, field in self.shared_caption_paths.items()}

    def _set_project_caption_form(self, values, enabled):
        synced_fields = (*PROMPT_KEYS, "trim_generated_captions")
        for name in synced_fields:
            self.caption_form.controls[name].blockSignals(True)
        self.caption_form.set_values(values)
        for name in synced_fields:
            control = self.caption_form.controls[name]
            control.blockSignals(False)
        self.caption_form.setEnabled(enabled)
        self.prompt_preset.setEnabled(enabled)
        self.reset_system_prompt.setEnabled(enabled)
        self.reset_user_prompt.setEnabled(enabled)
        self.reset_all_caption_settings_button.setEnabled(enabled)
        for reset in (self.reset_refine_system_prompt, self.reset_refine_user_prompt, self.reset_refine_prompts_button):
            reset.setEnabled(enabled)
        self.save_caption_settings_button.setEnabled(enabled)

    def _set_project_training_values(self, values):
        previous_model = self.model_field.value()
        output = self.training_controls["output_dir"]
        resume = self.training_controls["resume_from"]
        with (QSignalBlocker(self.model_field), QSignalBlocker(self.training_controls["mode"]),
              QSignalBlocker(output), QSignalBlocker(resume)):
            for form in self.training_forms:
                form.set_values(values)
        self._training_mode = self.training_controls["mode"].currentText()
        self._committed_resume = resume.value()
        self.refresh_checkpoint_steps()
        if self.model_field.value() != previous_model:
            self.stop_tokens()

    def set_project(self, project, *, created=False):
        if not self.save_caption() or not self.save_project_caption_form() or not self.save_project_training_form():
            return
        saved = load_project_caption_settings(project)
        saved_training, mode_profiles, branch_outputs = load_project_training_profiles(project)
        values = self._caption_defaults | self._shared_caption_path_values()
        # Projects saved before this option returned kept full generated text.
        values["trim_generated_captions"] = created
        legacy_project = self._legacy_caption_project
        if not created and legacy_project and Path(legacy_project).expanduser().resolve() == project.root:
            values.update({key: value for key, value in self._legacy_caption.items()
                           if key in self._caption_defaults and key not in PROMPT_KEYS and key not in CAPTION_PATH_FIELDS})
            values.update(migrate_legacy_prompts(self._legacy_caption))
        values.update(saved or {})
        presets = values.pop("prompt_presets", None)
        self._prompt_presets = default_prompt_presets()
        if presets is not None:
            self._prompt_presets.update(presets)
        else:
            existing = {name: values[name] for name in PROMPT_KEYS}
            if saved is not None or (not created and legacy_project and Path(legacy_project).expanduser().resolve() == project.root):
                self._prompt_presets["description"] = dict(existing)
        self._prompt_preset = "description"
        with QSignalBlocker(self.prompt_preset):
            self.prompt_preset.setCurrentIndex(self.prompt_preset.findData(self._prompt_preset))
        values.update(self._prompt_presets[self._prompt_preset])
        self._legacy_caption = {}
        self._legacy_caption_project = ""
        training = self._training_defaults | self.shared_training_model.values()
        if saved_training is not None:
            training = saved_training.to_dict()
        elif (not created and self._legacy_training_project
              and Path(self._legacy_training_project).expanduser().resolve() == project.root):
            training.update({name: value for name, value in self._legacy_training.items() if name in training})
        self._legacy_training = {}
        self._legacy_training_project = ""
        self.project = project
        self.clear_bulk_inputs()
        self.bulk_operation.setCurrentIndex(0)
        project.caption_counter = self.local_counter
        self._set_project_caption_form(values, True)
        self._training_mode_profiles = mode_profiles
        self._suggested_branch_outputs = branch_outputs
        self.refresh_saved_runs()
        self._set_project_training_values(training)
        self.purge_project_button.setEnabled(True)
        self.save_training_settings_button.setEnabled(True)
        self.reset_all_training_settings_button.setEnabled(True)
        self.entry_id = None
        self.settings["last_project"] = str(project.root)
        datasets = project.finalized_datasets(include_all=True)
        self.project_dataset_button.setEnabled(bool(datasets))
        if saved_training is None:
            if not self.training_controls["dataset_path"].value():
                first_bucket = next((path for path in datasets if (path / "manifest.json").is_file()), "")
                self._select_project_dataset(first_bucket)
            self._suggest_run()
        self.refresh_images()
        if not project.entries and self.model_field.value():
            self.request_token_count()
        self.save_settings()

    @staticmethod
    def _inside_project(value, root):
        if not value:
            return False
        path = Path(os.path.abspath(os.path.expanduser(value)))
        return path == root or root in path.parents

    def _suggest_run(self):
        if not self.project:
            return
        field = self.training_controls["output_dir"]
        if field.value():
            return
        root = self.project.root / "runs"
        if root.is_symlink():
            return
        reserved = {Path(os.path.abspath(os.path.expanduser(profile["output_dir"])))
                    for profile in self._training_mode_profiles.values() if profile.get("output_dir")}
        number = 1
        while True:
            candidate = root / f"Run-{number}"
            if candidate not in reserved and not candidate.exists() and not candidate.is_symlink():
                field.set_value(candidate)
                return
            number += 1

    def _select_project_dataset(self, path):
        dataset = self.training_controls["dataset_path"]
        if dataset.value() == str(path):
            return
        dataset.set_value(path)
        self.training_controls["resume_from"].set_value("")
        self.clear_suggested_branch_output()
        output = self.training_controls["output_dir"]
        if self._inside_project(output.value(), self.project.root / "runs"):
            current = Path(output.value()).expanduser()
            if current.exists() or current.is_symlink():
                output.set_value("")

    def choose_project_dataset(self):
        if not self.project:
            return
        datasets = self.project.finalized_datasets(include_all=True)
        if not datasets:
            self.project_dataset_button.setEnabled(False)
            self.status.setText("Finalize images in this project to create training datasets.")
            return
        folder = self.project.root / "finalized"
        labels = []
        for path in datasets:
            label = " / ".join(path.relative_to(folder).parts)
            if path.parent == folder and not (path / "manifest.json").is_file():
                label += " / All aspect ratios"
            labels.append(label)
        current = self.training_controls["dataset_path"].value()
        index = next((i for i, path in enumerate(datasets) if str(path) == current), 0)
        selected, accepted = QInputDialog.getItem(self, "Choose project dataset", "Finalized dataset", labels, index, False)
        if accepted:
            path = datasets[labels.index(selected)]
            self._select_project_dataset(path)
            self._suggest_run()
            if self.save_settings():
                self.status.setText(f"Selected {selected} for training.")

    def new_project(self):
        parent = Path(self.projects_location.value() or projects_dir()).expanduser().resolve()
        default_name = "New project"
        number = 2
        while (parent / default_name).exists() or (parent / default_name).is_symlink():
            default_name = f"New project {number}"
            number += 1
        name, accepted = QInputDialog.getText(self, "New project", f"Project name:\nCreate inside {parent}", text=default_name)
        if not accepted:
            return
        try:
            destination = parent / validate_project_name(name)
            if destination.exists() or destination.is_symlink():
                raise ValueError("A project or folder already uses that name. Choose another name or open the existing project.")
            self.set_project(DatasetProject.create(destination), created=True)
        except Exception as exc:
            self.error(str(exc))

    def purge_project(self):
        if not self.project or self.task or self.process:
            return
        if not self.save_project_caption_form():
            return
        self._pending_purge = None
        self.run_task("Checking project contents…", lambda task: preview_project_purge(self.project.root),
                      lambda preview: setattr(self, "_pending_purge", preview), cancellable=False)
        if self.task:
            self.task.finished.connect(self._confirm_project_purge)

    def _confirm_project_purge(self):
        preview = getattr(self, "_pending_purge", None)
        self._pending_purge = None
        if preview is None:
            return
        prompt = (f"Permanently delete {preview.path} and everything inside?\n"
                  f"{preview.files} files · {preview.directories} folders · {preview.bytes / 2**30:.2f} GiB\n\n"
                  "This cannot be undone. Finalized datasets, runs, checkpoints, and logs inside this folder will be deleted. "
                  "Original images, shared models, and older outputs outside the folder are kept.\n\n"
                  f"Type the project name exactly to confirm: {preview.path.name}")
        text, accepted = QInputDialog.getText(self, "Fully purge project", prompt)
        if not accepted:
            self.status.setText("Project purge cancelled.")
            return
        if text != preview.path.name:
            self.error("The name did not match. The project was not deleted.")
            return
        def work(task):
            try:
                purge_project(preview)
            except Exception as exc:
                raise RuntimeError(f"Purge failed and removal may be partial. Inspect the project folder: {exc}") from exc
        def done(_):
            old = preview.path
            for field in (self.export_model, self.export_output):
                if self._inside_project(field.value(), old):
                    field.set_value("")
            for name, field in self.shared_caption_paths.items():
                if self._inside_project(field.value(), old):
                    field.set_value(self._caption_defaults[name])
            self.project = None
            self.clear_bulk_inputs()
            self.bulk_operation.setCurrentIndex(0)
            self._prompt_presets = default_prompt_presets()
            self._prompt_preset = "description"
            with QSignalBlocker(self.prompt_preset):
                self.prompt_preset.setCurrentIndex(0)
            if self._inside_project(self.shared_training_model.controls["model_path"].value(), old):
                self.shared_training_model.set_values({name: self._training_defaults[name]
                                                       for name in TRAINING_MODEL_FIELDS})
            self.prompt_timer.stop()
            self._set_project_caption_form(self._caption_defaults | self._shared_caption_path_values(), False)
            self._training_mode_profiles.clear()
            self._suggested_branch_outputs.clear()
            self.refresh_saved_runs()
            self._set_project_training_values(self._training_defaults | self.shared_training_model.values())
            self.entry_id = None
            self.purge_project_button.setEnabled(False)
            self.project_dataset_button.setEnabled(False)
            self.save_training_settings_button.setEnabled(False)
            self.reset_all_training_settings_button.setEnabled(False)
            self.refresh_images()
            self.project_label.setText("No project open · Original images are never modified")
            self.logs.clear()
            self.training_progress.setValue(0)
            self.save_settings()
            self.status.setText(f"Purged project {old.name}.")
        self.run_task("Permanently removing the confirmed project…", work, done, cancellable=False)

    def open_project(self):
        path = file_dialogs.get_existing_directory(self, "Open dataset project", self.projects_location.value(), options=FILE_DIALOG_OPTIONS)
        if path:
            try:
                self.set_project(DatasetProject.open(path))
            except Exception as exc:
                self.error(str(exc))

    def remove_selected_images(self):
        if not self.project or self.task or self.process:
            return
        selected = {item.data(Qt.ItemDataRole.UserRole) for item in self.images.selectedItems()}
        if not selected:
            self.status.setText("Select one or more images to remove.")
            return
        count = len(selected)
        answer = QMessageBox.question(
            self, "Remove draft images",
            f"Remove {count} selected image{'s' if count != 1 else ''} and their captions from this draft?\n\n"
            "The remaining draft images and captions will be renumbered. Original files and finalized datasets are kept.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if not self.save_caption():
            return
        project = self.project
        current_row = max(0, self.images.currentRow())
        next_row = sum(entry.id not in selected for entry in project.entries[:current_row])

        def done(removed):
            # A reused ID can now belong to a different image.
            self.entry_id = None
            next_id = min(next_row + 1, len(project.entries))
            self.refresh_images(next_id or None)
            self.status.setText(f"Removed {removed} draft image{'s' if removed != 1 else ''}. Draft numbering updated.")

        self.run_task("Removing images and updating draft numbering…", lambda task: remove_images(project, selected),
                      done, cancellable=False)

    def refresh_images(self, select_id=None):
        self.caption_suggestions.refresh(self.project)
        self.thumbnail_timer.stop()
        self._thumbnail_ids.clear()
        self.images.blockSignals(True)
        self.images.clear()
        if self.project:
            for entry in self.project.entries:
                item = QListWidgetItem(self._image_item_text(entry))
                item.setData(Qt.ItemDataRole.UserRole, entry.id)
                # Reserve stable rows while thumbnails are loaded on demand.
                # File-backed QIcons can decode/cache every full-size image at
                # once, making a large dataset slow to open and memory hungry.
                item.setSizeHint(QSize(200, 86))
                self.images.addItem(item)
            count = len(self.project.entries)
            self.project_label.setText(f"{self.project.root} · {count} {'image' if count == 1 else 'images'}")
        self.images.blockSignals(False)
        self.study_button.setEnabled(self.images.count() > 0)
        if self.images.count():
            index = next((i for i, e in enumerate(self.project.entries) if e.id == select_id), 0)
            self.images.setCurrentRow(index)
        else:
            self.entry_id = None
            self._caption_dirty = False
            self.loaded_pixmap = QPixmap()
            self.preview.set_image(self.loaded_pixmap)
            self.image_info.setText("RGB PNG · Metadata removed · 64-pixel bucket grid")
            for editor in (self.caption, self.tags_caption):
                with QSignalBlocker(editor):
                    editor.load_caption("")
            self._show_token_status("CLIP-L —/77 · CLIP-G —/77")
        self.update_clear_captions_button()
        self.update_resume_crops_button()
        self._queue_thumbnail_load()

    def _queue_thumbnail_load(self, *_):
        if hasattr(self, "thumbnail_timer"):
            self.thumbnail_timer.start(0)

    def _load_image_thumbnail(self, path):
        reader = QImageReader(str(path))
        size = reader.size()
        if size.isValid():
            reader.setScaledSize(size.scaled(self.images.iconSize(), Qt.AspectRatioMode.KeepAspectRatio))
        return QIcon(QPixmap.fromImage(reader.read()))

    def _load_visible_thumbnails(self):
        if self.task or not self.project or not self.images.isVisible() or not self.images.count():
            return
        viewport = self.images.viewport()
        if viewport.height() <= 0:
            return
        first = self.images.indexAt(QPoint(1, 1)).row()
        last = self.images.indexAt(QPoint(1, viewport.height() - 1)).row()
        first = max(0, first - 2)
        last = min(self.images.count() - 1, (last if last >= 0 else self.images.count() - 1) + 2)
        loaded = 0
        for row in range(first, last + 1):
            item = self.images.item(row)
            entry_id = item.data(Qt.ItemDataRole.UserRole)
            if entry_id in self._thumbnail_ids:
                continue
            item.setIcon(self._load_image_thumbnail(self.project.image_path(entry_id)))
            self._thumbnail_ids.add(entry_id)
            loaded += 1
            if loaded == 4:
                # Bound synchronous decoding so scrolling/caption editing can
                # proceed between small batches, even on slower local disks.
                self.thumbnail_timer.start(0)
                break

    def select_image(self, row):
        if not self.save_caption():
            project, entry_id = self.project, self.entry_id
            selected = set(self._editor_selected_ids)
            # A mouse click can finish changing selection after currentRowChanged.
            # Restore once Qt has completed the click (or programmatic selection).
            def restore_selection():
                if self.project is not project or self.entry_id != entry_id:
                    return
                with QSignalBlocker(self.images):
                    for i in range(self.images.count()):
                        item = self.images.item(i)
                        number = item.data(Qt.ItemDataRole.UserRole)
                        if number == entry_id:
                            self.images.setCurrentRow(i, QItemSelectionModel.SelectionFlag.NoUpdate)
                            self.images.scrollToItem(item)
                        item.setSelected(number in selected)
                self.update_clear_captions_button()
            QTimer.singleShot(0, self.images, restore_selection)
            return
        if not self.project or row < 0:
            self.entry_id = None
            for editor in (self.caption, self.tags_caption):
                with QSignalBlocker(editor):
                    editor.load_caption("")
            self.loaded_pixmap = QPixmap()
            self.preview.set_image(self.loaded_pixmap)
            self.sync_caption_lock()
            return
        entry = self.project.entries[row]
        self.entry_id = entry.id
        # Draft renumbering can reuse a filename for different pixels.
        reader = QImageReader(str(self.project.image_path(entry.id)))
        self.loaded_pixmap = QPixmap.fromImage(reader.read())
        self.preview.set_image(self.loaded_pixmap)
        self._show_image_info(entry)
        self._load_caption_editors(entry.id)
        self._editor_selected_ids = self._selected_caption_ids
        self.sync_caption_lock()
        self.request_token_count()

    def _load_caption_editors(self, entry_id):
        self.caption_suggestions.dismissed.emit()
        self._caption_load_error = False
        self._caption_dirty = False
        try:
            doc = self.project.caption_document(entry_id)
            values = (doc.description, doc.tags)
            self.caption_suggestions.remember(entry_id, doc)
        except (OSError, ValueError) as exc:
            self._caption_load_error = True
            for editor in (self.caption, self.tags_caption):
                with QSignalBlocker(editor):
                    editor.load_caption("")
                editor.setReadOnly(True)
            self.error(f"Caption format needs correction: {exc}")
            return
        for editor, value in zip((self.caption, self.tags_caption), values):
            with QSignalBlocker(editor):
                editor.load_caption(value)

    def reload_captions(self):
        self.caption_suggestions.refresh(self.project)
        # Clear the editor identity before reloading saved captions. The list
        # keeps its selection and scroll position because its rows are reused.
        for row, entry in enumerate(self.project.entries):
            self.images.item(row).setText(self._image_item_text(entry))
        self.entry_id = None
        self.select_image(self.images.currentRow())

    @staticmethod
    def _image_item_text(entry):
        flag = "⚠ " if entry.caption_incomplete_reason else ""
        locked = "\n[Locked]" if entry.caption_locked else ""
        return f"{flag}{entry.image}\n{entry.width} × {entry.height}{locked}"

    def _show_image_info(self, entry):
        message = f"{entry.image} · {entry.width} × {entry.height} · {entry.fit} · RGB PNG · Metadata removed"
        if entry.caption_locked:
            message += " · Caption locked"
        if entry.caption_incomplete_reason:
            message += " · Incomplete: edit or re-caption before finalizing"
        self.image_info.setText(message)

    def enlarge_preview(self):
        project = self.project
        row = self.images.currentRow()
        if not project or row < 0 or self.loaded_pixmap.isNull():
            return
        entries = tuple(project.entries)

        def load_image(index):
            try:
                path = project.image_path(entries[index].id)
            except (OSError, ValueError):
                return QPixmap()
            return QPixmap.fromImage(QImageReader(str(path)).read())

        filenames = tuple(entry.image for entry in entries)
        viewer = ImageViewer(filenames, row, self.loaded_pixmap, load_image, self)

        def select_last_viewed(_result):
            index = viewer.last_viewed_index
            item = self.images.item(index)
            if self.project is not project or item is None or item.data(Qt.ItemDataRole.UserRole) != entries[index].id:
                return
            if index != self.images.currentRow() or not item.isSelected():
                self.images.setCurrentRow(index, QItemSelectionModel.SelectionFlag.ClearAndSelect)
            self.images.scrollToItem(item)
            editor = self.caption_tabs.currentWidget()
            editor.moveCursor(QTextCursor.MoveOperation.End)
            self.activateWindow()
            editor.setFocus()

        viewer.finished.connect(select_last_viewed)
        viewer.open()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = event.size().width() < 1100
        self.sidebar.setVisible(not compact)
        self.compact_navigation.setVisible(compact)
        short = event.size().height() < 740
        self.preview.setMinimumHeight(140 if short else 240)
        for editor in (self.caption, self.tags_caption):
            editor.setMinimumHeight(80 if short else 130)
        self._queue_thumbnail_load()

    def showEvent(self, event):
        super().showEvent(event)
        self._queue_thumbnail_load()

    def caption_changed(self):
        if not self.project or self.entry_id is None or self.local_counter is None or self._caption_load_error:
            return
        self._caption_dirty = True
        self.caption_timer.start()
        self.sync_caption_lock()
        self.request_token_count()

    def save_caption(self):
        if not self._caption_dirty or self._caption_load_error:
            return True
        if self.project is not None and self.entry_id is not None:
            self.caption_timer.stop()
            try:
                entry = self.project._entry(self.entry_id)
                if not entry.caption_locked:
                    doc = self.project.caption_document(self.entry_id)
                    edited = doc.with_body("description", self.caption.toPlainText()).with_body("tags", self.tags_caption.toPlainText())
                    if edited != doc:
                        self.project.save_caption(self.entry_id, edited.serialize("both"))
                        self.caption_suggestions.remember(self.entry_id, edited)
                for row in range(self.images.count()):
                    item = self.images.item(row)
                    if item.data(Qt.ItemDataRole.UserRole) == entry.id:
                        item.setText(self._image_item_text(entry))
                        break
                self._show_image_info(entry)
                self.request_token_count()
                self._caption_dirty = False
            except Exception as exc:
                self.error(str(exc))
                return False
        return True

    def focus_caption_section(self, index):
        self.caption_view.setCurrentIndex(index)
        self.caption_tabs.currentWidget().setFocus()

    def sync_caption_lock(self):
        entry = next((entry for entry in self.project.entries if entry.id == self.entry_id), None) if self.project else None
        total = len(self._selected_caption_ids)
        unlocked = self._unlocked_selected_count
        mixed = 0 < unlocked < total
        checked = Qt.CheckState.Checked if total and not unlocked else Qt.CheckState.Unchecked
        with QSignalBlocker(self.caption_lock):
            self.caption_lock.setTristate(mixed)
            self.caption_lock.setCheckState(Qt.CheckState.PartiallyChecked if mixed else checked)
        filled = self.caption.toPlainText().strip() and self.tags_caption.toPlainText().strip()
        checking_visible_pair = self._selected_caption_ids == (self.entry_id,)
        lockable = self.local_counter is not None and (not checking_visible_pair or (filled and not self._caption_load_error))
        self.caption_lock.setEnabled(bool(total and (not unlocked or lockable)))
        self.trim_button.setEnabled(bool(unlocked and self.local_counter is not None))
        for editor in (self.caption, self.tags_caption):
            editor.setReadOnly(entry is None or entry.caption_locked or self.local_counter is None or self._caption_load_error)

    def trim_selected_captions(self):
        if self.trim_button.isEnabled():
            self._change_selected_captions("trim")

    def set_current_caption_locked(self, locked):
        action = "lock" if locked else "unlock"
        self._change_selected_captions(action)

    def _change_selected_captions(self, action):
        project = self.project
        ids = self._selected_caption_ids
        if not project or not ids or self.task or self.process or not self.save_caption():
            self.sync_caption_lock()
            return
        if action != "unlock" and self.local_counter is None:
            self.sync_caption_lock()
            return
        # Snapshot the IDs once, including across a confirmation and its retry.
        self.sync_caption_lock()
        verb = {"lock": "Locked", "unlock": "Unlocked", "trim": "Trimmed"}[action]

        def work(approve):
            if action == "trim":
                return project.trim_captions(ids)
            try:
                return project.set_captions_locked(ids, action == "lock", approve_trim=approve)
            except CaptionTrimRequired as exc:
                return str(exc)

        def done(result):
            if isinstance(result, str):
                choice = QMessageBox.question(
                    self, "Shorten captions and lock editing?",
                    f"{result}\n\nShorten the overlong sections to fit both text encoders and lock the selection?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                if choice == QMessageBox.StandardButton.Yes:
                    run(True)
                return
            if result:
                if len(ids) == 1 and self.entry_id in ids:
                    entry = project._entry(self.entry_id)
                    self._load_caption_editors(entry.id)
                    self.images.currentItem().setText(self._image_item_text(entry))
                    self._show_image_info(entry)
                    self.request_token_count()
                else:
                    self.reload_captions()
            self.update_clear_captions_button()
            self.status.setText(f"{verb} {result:,} caption pair{'s' if result != 1 else ''}.")
            if action == "unlock" and result and self.entry_id in ids:
                self.caption_tabs.currentWidget().moveCursor(QTextCursor.MoveOperation.End)
                self.caption_tabs.currentWidget().setFocus()

        def run(approve):
            if len(ids) == 1:
                try:
                    result = work(approve)
                except Exception as exc:
                    self.error(str(exc))
                    return
                done(result)
                return
            # Keep scanning, tokenizer work and disk writes off the UI thread.
            # Prompt after task teardown so an approved retry can use the same worker path.
            result = []
            self.run_task("Updating selected captions…", lambda task: work(approve), result.append,
                          cancellable=False, after_finished=lambda: done(result[0]) if result else None)

        run(False)

    def model_changed(self, *_):
        if not self.save_caption():
            return
        self.stop_tokens()
        self.request_token_count()

    def stop_tokens(self):
        process = self.token_process
        self.token_process = None
        if self._token_startup is not None and not self._token_startup.done():
            self._token_startup.set_exception(RuntimeError("The selected tokenizer changed. Retry the import."))
        self._token_startup = None
        if process:
            process.kill()
            process.waitForFinished(1000)
            process.deleteLater()
        self.token_buffer = b""
        self.token_ready = False
        self.local_counter = None
        if self.project:
            self.project.caption_counter = None
        for editor in (self.caption, self.tags_caption):
            editor.set_counter(None)
        self.update_clear_captions_button()

    def process_environment(self):
        environment = QProcessEnvironment()
        for name, value in offline_environment().items():
            environment.insert(name, value)
        return environment

    def _show_token_status(self, message, *, over_limit=False):
        style = "color: #ff8797;" if over_limit else ""
        if self.tokens_label.styleSheet() != style:
            self.tokens_label.setStyleSheet(style)
        self.tokens_label.setText(message)

    def request_token_count(self):
        if self.local_counter is not None:
            section = self.active_section()
            text = self.caption_tabs.currentWidget().toPlainText()
            count = self.local_counter.count(text)
            message = f"{section.title()} · CLIP-L {count.clip_l}/77 · CLIP-G {count.clip_g}/77"
            if not count.valid:
                message += " · Over limit"
            self._show_token_status(message, over_limit=not count.valid)
            return
        if not hasattr(self, "runtime") or not self.model_field.value():
            self._show_token_status("Select a base model in Training for exact counts")
            return
        self._start_tokenizer()

    def _start_tokenizer(self):
        if self.token_process is None:
            self._token_startup = Future()
            process = QProcess(self)
            self.token_process = process
            process.setProcessEnvironment(self.process_environment())
            process.readyReadStandardOutput.connect(lambda: self.read_tokens(process))
            process.errorOccurred.connect(lambda _: self.token_failed(process, "Tokenizer runtime unavailable; see Models & runtime"))
            process.finished.connect(lambda *_: self.token_failed(process, "Tokenizer stopped; check runtime and base model"))
            deadline = QTimer(process)
            deadline.setSingleShot(True)
            deadline.timeout.connect(lambda: self.token_failed(process, "Tokenizer startup timed out"))
            deadline.start(TOKENIZER_STARTUP_SECONDS * 1000)
            process.start(self.runtime.value(), ["-m", "sdxl_trainer.runtime", "tokens", "--model", self.model_field.value()])
        return self._token_startup

    def _import_caption_counter(self):
        """Capture one tokenizer for the batch. Only a valid sidecar waits for startup."""
        counter = self.local_counter
        if counter is not None:
            return lambda: counter
        if not self.model_field.value():
            return None
        startup = self._start_tokenizer()

        def get_counter():
            # The GUI handles process signals while the import thread waits.
            try:
                return startup.result(timeout=TOKENIZER_STARTUP_SECONDS + 5)
            except TimeoutError as exc:
                raise RuntimeError("Tokenizer startup timed out. Check the selected runtime and base model, then retry.") from exc

        return get_counter

    def token_failed(self, process, message):
        if process is self.token_process:
            self._show_token_status(message)
            self.token_process = None
            self._token_startup.set_exception(RuntimeError(
                f"{message}. Check the selected runtime and base model, then retry the import."
            ))
            self.token_ready = False
            self.token_buffer = b""
            self.local_counter = None
            if self.project:
                self.project.caption_counter = None
            self.sync_caption_lock()
            if process.state() == QProcess.ProcessState.NotRunning:
                process.deleteLater()
            else:
                process.finished.connect(process.deleteLater)
                process.kill()

    def read_tokens(self, process=None):
        process = self.token_process if process is None else process
        if process is None or process is not self.token_process:
            return
        self.token_buffer += bytes(process.readAllStandardOutput())
        if len(self.token_buffer) > 16 * 1024 * 1024:
            self.token_failed(process, "Tokenizer descriptor exceeded its size limit.")
            return
        while b"\n" in self.token_buffer:
            line, self.token_buffer = self.token_buffer.split(b"\n", 1)
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if not isinstance(value, dict):
                self.token_failed(process, "Tokenizer returned an invalid startup response")
                return
            if "error" in value:
                self.token_failed(process, str(value["error"])[:300])
                return
            elif value.get("ready"):
                try:
                    self.local_counter = TokenCounter.from_descriptor(value["descriptor"])
                except (KeyError, ValueError, RuntimeError, ImportError) as exc:
                    self.token_failed(process, f"Exact caption tokenizer unavailable: {exc}")
                    return
                self.token_process = None
                self.token_ready = True
                self._token_startup.set_result(self.local_counter)
                if self.project:
                    self.project.caption_counter = self.local_counter
                for editor in (self.caption, self.tags_caption):
                    editor.set_counter(self.local_counter)
                self.sync_caption_lock()
                self.update_clear_captions_button()
                self.request_token_count()
                # Only the lightweight native tokenizers stay in the desktop.
                # Release the ML bootstrap process after its descriptor export.
                process.terminate()
                if not process.waitForFinished(1000):
                    process.kill()
                    process.waitForFinished(1000)
                process.deleteLater()

    def busy(self, active, text="Ready."):
        self.content.setEnabled(not active)
        self.cancel_button.setEnabled(active)
        self.activity.setRange(0, 0 if active else 1)
        self.activity.setValue(0)
        self.status.setText(text)

    def run_task(self, text, function, done=None, cancellable=True, *, on_finished=None, after_finished=None):
        if self.task or self.process or not self.save_caption():
            return
        self.busy(True, text)
        self.cancel_button.setEnabled(cancellable)
        task = Task(function, self)
        self.task = task
        task.progress.connect(self.status.setText)
        task.failed.connect(self.error)
        if done:
            task.result.connect(done)
        if on_finished:
            task.finished.connect(on_finished)
        task.finished.connect(self.task_finished)
        if after_finished:
            task.finished.connect(after_finished)
        task.start()

    def task_finished(self):
        task = self.task
        self.task = None
        self.busy(False, self.status.text())
        self._queue_thumbnail_load()
        if task:
            task.deleteLater()

    def import_images(self, folder):
        if self.task or self.process:
            return
        if not self.project:
            self.error("Create or open a dataset project first.")
            return
        if folder:
            path = file_dialogs.get_existing_directory(self, "Import original image folder", options=FILE_DIALOG_OPTIONS)
            paths = [path] if path else []
        else:
            paths, _ = file_dialogs.get_open_file_names(self, "Import original images", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)", options=FILE_DIALOG_OPTIONS)
        if not paths:
            return
        project = self.project
        fit = self.fit.currentData()
        background = self.background.text() if fit == "pad" else "#000000"
        recursive = self.recursive.isChecked()
        allow_upscale = self.allow_upscale.isChecked()
        if self.review_crops.isChecked():
            self.review_import_crops(project, paths, fit, background, recursive, allow_upscale)
            return

        get_counter = self._import_caption_counter()

        def work(task):
            skipped = []
            imported = project.import_images(paths, fit, background, recursive,
                                             allow_upscale=allow_upscale, on_skip=skipped.append,
                                             get_caption_counter=get_counter)
            return imported, len(skipped)

        self.run_task("Preparing clean PNG images…", work,
                      lambda result: self.finish_image_import(result, images_only=get_counter is None),
                      cancellable=False)

    def review_import_crops(self, project, paths, fit, background, recursive, allow_upscale):
        self._pending_crop_review = None
        try:
            existing = load_session(project)
        except Exception as exc:
            self.error(f"Could not open saved crop progress: {exc}")
            return
        if existing is not None and has_remaining(existing):
            self.status.setText("Continue the saved crop review before starting another folder.")
            self._pending_crop_review = project, existing
            self.open_crop_review()
            return

        def scan(task):
            def progress(index, total):
                if task.cancel.is_set():
                    raise InterruptedError
                if index == 1 or index == total or index % 20 == 0:
                    task.progress.emit(f"Reading image sizes for crop review · {index:,} / {total:,}")

            try:
                return project.scan_crop_sources(paths, recursive, on_source=progress)
            except InterruptedError:
                if not task.cancel.is_set():
                    raise
                return []

        def scanned(sources):
            if self.task.cancel.is_set():
                self.status.setText("Crop review cancelled.")
            else:
                try:
                    state = create_session(project, sources, fit, background, allow_upscale)
                    self._pending_crop_review = project, state
                    self.update_resume_crops_button()
                except Exception as exc:
                    self.error(f"Could not save crop progress: {exc}")

        self.run_task("Reading image sizes for crop review…", scan, scanned,
                      after_finished=self.open_crop_review)

    def open_crop_review(self):
        pending = getattr(self, "_pending_crop_review", None)
        self._pending_crop_review = None
        if pending is None:
            return
        project, state = pending
        sources = [source_from_dict(row["source"]) for row in state["rows"]]
        fit, background, allow_upscale = state["fit"], state["background"], state["allow_upscale"]
        caption_config = CaptionConfig(**self.caption_form.values())
        dialog = CropReviewDialog(sources, fit, background, allow_upscale=allow_upscale,
                                  caption_config=caption_config, session_state=state,
                                  save_callback=lambda updated: save_session(project, updated), parent=self)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        state = dialog.session_state
        dialog.deleteLater()
        self.update_resume_crops_button()
        if not accepted:
            self.status.setText("Crop progress saved. Use Resume Crops to continue.")
            return
        get_counter = self._import_caption_counter()

        def work(task):
            return import_approved(project, state, get_caption_counter=get_counter)

        completed = False
        def done(result):
            nonlocal completed
            completed = True
            entries, updated = result
            self.finish_image_import((entries, 0), images_only=get_counter is None)
            if has_remaining(updated):
                self._pending_crop_review = project, updated
            self.update_resume_crops_button()

        def refresh_after_import():
            if not completed:
                self.refresh_images(self.entry_id)
                self.update_resume_crops_button()

        self.run_task("Importing approved images and saving remaining crop progress…", work, done,
                      cancellable=False, on_finished=refresh_after_import, after_finished=self.open_crop_review)

    def update_resume_crops_button(self):
        available = False
        if self.project:
            try:
                state = load_session(self.project)
                available = state is not None and any(row["status"] != "Imported" for row in state["rows"])
                self.resume_crops_button.setToolTip("Continue this project's saved crop review.")
            except Exception as exc:
                available = True
                self.resume_crops_button.setToolTip(f"Saved crop progress needs attention: {exc}")
        self.resume_crops_button.setEnabled(available)

    def resume_crop_review(self):
        if not self.project or self.task or self.process or not self.save_caption():
            return
        try:
            state = load_session(self.project)
            if state is None:
                self.status.setText("No crop review is saved for this project.")
                self.update_resume_crops_button()
                return
            self._pending_crop_review = self.project, state
            self.open_crop_review()
        except Exception as exc:
            self.error(f"Could not resume crop progress: {exc}")

    def _scan_draft_crop_sources(self, project, paths, on_scanned, *, background, allow_missing):
        def scan(task=None):
            sources = {}
            for index, (entry_id, path) in enumerate(paths.items(), 1):
                if task is not None:
                    if task.cancel.is_set():
                        return None
                    if index == 1 or index == len(paths) or index % 20 == 0:
                        task.progress.emit(f"Reading originals for re-crop · {index:,} / {len(paths):,}")
                if allow_missing and not path.is_file():
                    sources[entry_id] = None
                else:
                    source, = project.scan_crop_sources([path])
                    sources[entry_id] = source
            return sources

        if not background:
            try:
                sources = scan()
            except (OSError, ValueError) as exc:
                self.error(str(exc))
                return
            on_scanned(sources)
            return

        # Release the scan's busy state before showing dialogs or starting
        # replacement work. A cancelled or failed scan never opens a review.
        results = []
        def finished():
            if task.cancel.is_set():
                self.status.setText("Re-crop review canceled.")
            elif results and self.project is project:
                on_scanned(results[0])
        self.run_task("Reading originals for re-crop…", scan, results.append, after_finished=finished)
        task = self.task

    def recrop_selected_image(self):
        if not self.project or self.task or self.process:
            return
        selected = {item.data(Qt.ItemDataRole.UserRole) for item in self.images.selectedItems()}
        if not selected or not self.save_caption():
            return
        project = self.project
        entries = [entry for entry in project.entries if entry.id in selected and not entry.caption_locked]
        if not entries:
            self.status.setText("Unlock a selected image before re-cropping it.")
            return
        background = len(entries) > 1
        def originals_scanned(sources):
            relocated = {}
            for entry in entries:
                if sources[entry.id] is None:
                    path, _ = file_dialogs.get_open_file_name(self, f"Locate the original for {entry.image}", "",
                        "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)", options=FILE_DIALOG_OPTIONS)
                    if not path:
                        return
                    relocated[entry.id] = Path(path)
            if relocated:
                self._scan_draft_crop_sources(project, relocated,
                    lambda replacements: self._review_draft_crops(project, entries, sources | replacements, relocated),
                    background=background, allow_missing=False)
            else:
                self._review_draft_crops(project, entries, sources, relocated)

        paths = {entry.id: Path(entry.source) for entry in entries}
        self._scan_draft_crop_sources(project, paths, originals_scanned, background=background, allow_missing=True)

    def _review_draft_crops(self, project, entries, sources, relocated):
        rows = []
        for entry in entries:
            source = sources[entry.id]
            reset = entry.id in relocated
            if not reset and entry.source_identity is not None and tuple(entry.source_identity) != source.identity:
                answer = QMessageBox.question(self, "Original source changed",
                    f"The original for {entry.image} changed since import. Open its current version for a new crop review?\n\n"
                    f"{source.path}",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
                if answer != QMessageBox.StandardButton.Yes:
                    return
                reset = True
            box = [0, 0, *source.size] if reset or not entry.source_crop_box else list(entry.source_crop_box)
            rows.append({"id": str(entry.id), "draft_name": entry.image, "fit": entry.fit, "background": entry.background,
                         "source": source_to_dict(source), "box": box, "bucket": [entry.width, entry.height],
                         "status": "Pending"})
        allow_upscale = self.allow_upscale.isChecked()
        first = rows[0]
        state = {"schema_version": 1, "session_id": uuid.uuid4().hex, "fit": first["fit"],
                 "background": first["background"], "allow_upscale": allow_upscale, "backdrop": 10,
                 "current": str(self.entry_id), "rows": rows}
        dialog = CropReviewDialog([source_from_dict(row["source"]) for row in rows], first["fit"], first["background"],
            allow_upscale=allow_upscale, caption_config=CaptionConfig(**self.caption_form.values()),
            session_state=state, parent=self)
        title = entries[0].image if len(entries) == 1 else f"{len(entries):,} selected images"
        dialog.setWindowTitle(f"Re-crop {title}")
        dialog.import_button.setText("Replace Draft Crop" if len(rows) == 1 else "Replace Approved Crops")
        crops = {}
        if dialog.exec() == QDialog.DialogCode.Accepted:
            crops = {int(row["id"]): crop_from_row(row) for row in dialog.session_state["rows"]
                     if row["status"] == "Approved"}
        dialog.deleteLater()
        if not crops:
            return
        target = f"Img-{next(iter(crops))}.png" if len(crops) == 1 else f"{len(crops):,} draft images"
        answer = QMessageBox.question(self, "Replace Approved Crops",
            f"Apply the approved crop to {target}?\n\nEach image keeps its Description and Tags.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
        if answer != QMessageBox.StandardButton.Yes:
            return

        def done(_):
            for index, entry in enumerate(project.entries):
                if entry.id in crops:
                    self.images.item(index).setText(self._image_item_text(entry))
            self._thumbnail_ids.difference_update(crops)
            self.entry_id = None
            self.select_image(self.images.currentRow())
            self.status.setText(f"Re-cropped {target}. Review the captions before finalizing.")
            self.caption_tabs.currentWidget().setFocus()

        self.run_task("Replacing approved draft crops…",
                      lambda _: project.recrop_images(crops, allow_upscale=allow_upscale), done, cancellable=False)

    def finish_image_import(self, result, *, skipped_in_review=0, images_only=False):
        imported, skipped = result
        if imported:
            self.refresh_images(imported[-1].id)
        count = len(imported)
        message = f"Imported {count} image{'s' if count != 1 else ''}."
        if skipped:
            message += f" Skipped {skipped} requiring upscaling."
        if count and images_only:
            message += " Select a local SDXL model before import to load matching caption text."
        if skipped_in_review:
            message += f" Skipped {skipped_in_review} during crop review."
        self.status.setText(message)

    def active_section(self):
        return "tags" if self.caption_tabs.currentIndex() == 1 else "description"

    def toggle_typing_suggestions(self, enabled):
        try:
            self._save_app_settings(typing_suggestions=enabled)
        except (OSError, ValueError) as exc:
            with QSignalBlocker(self.typing_suggestions):
                self.typing_suggestions.setChecked(self.caption_suggestions.enabled)
            self.error(f"Could not save typing suggestions preference: {exc}")
            return
        self.caption_suggestions.enabled = enabled
        self.caption_suggestions.refresh(self.project)

    def update_caption_workflow(self):
        self.caption_suggestions.dismissed.emit()
        manual = self.caption_workflow.currentData() == "manual"
        self.generate_tools.setVisible(not manual)
        self.manual_tools.setVisible(manual)
        self.update_clear_captions_button()
        self.request_token_count()

    def update_clear_captions_button(self):
        ids = {item.data(Qt.ItemDataRole.UserRole) for item in self.images.selectedItems()}
        self._selected_caption_ids = tuple(sorted(ids))
        current = self.images.currentItem()
        if (current.data(Qt.ItemDataRole.UserRole) if current else None) == self.entry_id:
            self._editor_selected_ids = self._selected_caption_ids
        unlocked = {entry.id for entry in self.project.entries if not entry.caption_locked} if self.project else set()
        self._unlocked_selected_count = len(ids & unlocked)
        selected = self._unlocked_selected_count > 0
        ready = self.local_counter is not None
        for control in (self.gen_description_button, self.gen_tags_button, self.gen_both_button,
                        self.gen_append_button, self.refine_captions_button, self.clear_captions_button):
            control.setEnabled(bool(selected and ready))
        section = self.active_section().title()
        self.refine_captions_button.setText(f"Refine {section}")
        self.clear_captions_button.setText(f"Clear {section}")
        self.caption_all_empty_button.setEnabled(bool(ready and unlocked))
        self.recrop_button.setEnabled(selected)
        self.remove_images_button.setEnabled(bool(ids))
        self.update_bulk_controls()
        self.sync_caption_lock()

    @property
    def bulk_text(self):
        return self.bulk_inputs.currentWidget()

    def clear_bulk_inputs(self):
        for i in range(self.bulk_inputs.count()):
            self.bulk_inputs.widget(i).load_caption("")

    def update_bulk_controls(self):
        section = self.active_section().title()
        choice = self.bulk_operation.currentData()
        self.bulk_inputs.setVisible(choice != "clear")
        self.bulk_text.set_counter(self.local_counter)
        self.bulk_text.setReadOnly(self.project is None)
        count = self._unlocked_selected_count
        verb = {"prepend": "Prepend to", "append": "Append to", "empty": "Fill Empty", "clear": "Clear"}.get(choice)
        self.bulk_apply.setText(f"{verb} {section} ({count:,})" if verb else "Apply")
        self.bulk_apply.setEnabled(bool(verb and self.local_counter and count and
                                       (choice == "clear" or self.bulk_text.toPlainText().strip())))

    def clear_selected_captions(self, *, reset_bulk_text=False):
        if not self.project or self.task or self.process:
            return
        ids = {item.data(Qt.ItemDataRole.UserRole) for item in self.images.selectedItems()}
        selected = tuple(entry.id for entry in self.project.entries if entry.id in ids and not entry.caption_locked)
        if not selected:
            self.status.setText("Select unlocked captions to clear; locked captions are protected.")
            return
        project = self.project
        target = self.active_section()
        editor = self.bulk_text
        count = len(selected)
        answer = QMessageBox.question(
            self, "Clear selected captions",
            f"Clear {target.title()} for {count} selected image(s)?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes or not self.save_caption():
            return

        def done(changed):
            if reset_bulk_text:
                editor.clear()
            self.reload_captions()
            self.status.setText(f"Cleared {changed} caption{'s' if changed != 1 else ''}.")

        self.run_task("Clearing selected captions…", lambda task: project.clear_captions(selected, target=target),
                      done, cancellable=False)

    def bulk_caption(self):
        if (not self.project or self.task or self.process or self.local_counter is None
                or self.caption_workflow.currentData() != "manual"):
            return
        choice = self.bulk_operation.currentData()
        if choice == "clear":
            self.clear_selected_captions(reset_bulk_text=True)
            return
        if choice not in ("prepend", "append", "empty") or not self.save_caption():
            return
        project = self.project
        selected = {item.data(Qt.ItemDataRole.UserRole) for item in self.images.selectedItems()}
        ids = tuple(entry.id for entry in project.entries if entry.id in selected and not entry.caption_locked)
        if not ids:
            self.status.setText("No unlocked images in this selection.")
            return
        target = self.active_section()
        editor = self.bulk_text
        text = editor.toPlainText().strip()
        if not text:
            return

        def work(task):
            return project.apply_bulk_caption(text, prepend=choice == "prepend", only_empty=choice == "empty",
                                              append=choice == "append", image_ids=ids, target=target)

        def done(changed):
            editor.clear()
            self.reload_captions()
            self.status.setText(f"Updated {target.title()} for {changed} image(s).")
        self.run_task("Updating draft captions…", work, done, cancellable=False)

    def auto_caption(self, all_empty, *, target=None, refine=False, append=False):
        if self.task or self.process:
            return
        project = self.project
        if not project or not project.entries:
            self.error("Import an image first.")
            return
        if self.local_counter is None:
            self.request_token_count()
            self.error("Load the local SDXL tokenizers before generating captions.")
            return
        if not self.save_caption() or not self.save_project_caption_form():
            return
        target = target or self.active_section()
        targets = ("description", "tags") if target == "both" else (target,)
        selected = {item.data(Qt.ItemDataRole.UserRole) for item in self.images.selectedItems()}
        jobs = []
        for entry in project.entries:
            if entry.caption_locked or (not all_empty and entry.id not in selected):
                continue
            try:
                doc = project.caption_document(entry.id)
            except (ValueError, OSError) as exc:
                self.error(f"Cannot read the draft caption for {entry.image}: {exc}")
                return
            sections = tuple(section for section in targets
                             if (not all_empty or not doc.body(section).strip())
                             and (not refine or doc.body(section).strip()))
            if sections:
                jobs.append((entry, sections))
        if not jobs:
            self.status.setText("No unlocked captions match this selection, section, and operation.")
            return
        if refine and QMessageBox.question(self, "Refine selected captions",
                f"Refine the chosen sections for {len(jobs)} images? Other sections and locked captions are kept.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
            return
        config = CaptionConfig(**self.caption_form.values())
        counter = self.local_counter
        presets = {name: dict(value) for name, value in self._prompt_presets.items()}
        errors = []
        for section in {section for _, sections in jobs for section in sections}:
            errors.extend(replace(config, **presets[section]).validate())
        if errors:
            self.error("\n".join(dict.fromkeys(errors)))
            return
        completed = False

        def work(task):
            first_section = jobs[0][1][0]
            unchanged_appends = 0
            server = CaptionServer(replace(config, **presets[first_section]))
            try:
                server.start(task.cancel)
                for index, (entry, sections) in enumerate(jobs):
                    if task.cancel.is_set():
                        raise InterruptedError("Captioning cancelled; completed image pairs are retained.")
                    doc = project.caption_document(entry.id)
                    updates, reasons = {}, []
                    for section in sections:
                        if task.cancel.is_set():
                            raise InterruptedError("Captioning cancelled; this unfinished pair was not saved.")
                        task.progress.emit(f"{'Refining' if refine else 'Captioning'} {entry.image} · {section.title()} · {index + 1}/{len(jobs)}")
                        # Prompts change per body; the loaded model/server stays the same.
                        server.config = replace(config, **presets[section])
                        existing = doc.body(section)
                        result = (server.refine(project.image_path(entry.id), existing, task.cancel) if refine
                                  else server.caption(project.image_path(entry.id), task.cancel))
                        text = str(result).strip()
                        check_caption_body(text)
                        if not text:
                            raise ValueError(f"{entry.image}: {section} generation returned no caption.")
                        if getattr(result, "truncated", False):
                            reasons.append(f"{section.title()}: {getattr(result, 'reason', '') or 'Generation did not finish.'}")
                        if append:
                            text = append_generated_text(existing, text, counter if config.trim_generated_captions else None)
                            if text == existing and config.trim_generated_captions:
                                unchanged_appends += 1
                        elif config.trim_generated_captions:
                            text = counter.truncate(text)
                        updates[section] = text
                    if task.cancel.is_set():
                        raise InterruptedError("Captioning cancelled; this unfinished pair was not saved.")
                    previous = entry.caption_incomplete_reason
                    if previous and append:
                        reasons.insert(0, previous)
                    project.save_generated_bodies(entry.id, updates, "; ".join(dict.fromkeys(reasons)))
                return len(jobs), unchanged_appends
            finally:
                server.stop()

        def complete(result):
            nonlocal completed
            completed = True
            count, unchanged = result
            message = f"Processed {count} image{'s' if count != 1 else ''}."
            if unchanged:
                message += f" Kept the existing text in {unchanged} section(s) with no fitting addition."
            self.status.setText(message)
            if project.incomplete_captions():
                self._warn_incomplete_captions()

        def refresh_after_captioning():
            self.reload_captions()
            if not completed and project.incomplete_captions():
                self._warn_incomplete_captions()

        self.run_task("Loading local caption model…", work, complete, on_finished=refresh_after_captioning)

    def _warn_incomplete_captions(self):
        pending = self.project.incomplete_captions()
        if pending:
            details = "\n".join(f"{entry.image}: {entry.caption_incomplete_reason}" for entry in pending)
            QMessageBox.warning(self, "Incomplete captions", f"The available text was saved for {len(pending)} incomplete caption(s). Edit or re-caption each one before finalizing:\n\n{details}")

    def study_dataset(self):
        project = self.project
        if not project or not project.entries or self.task or self.process:
            return
        overrides = {}
        if self.entry_id is not None and self._caption_dirty and not self._caption_load_error:
            # Study the latest edit, even if the previous autosave failed.
            overrides[self.entry_id] = CaptionDocument(description=self.caption.toPlainText(), tags=self.tags_caption.toPlainText())
        dialog = StudyDatasetDialog(
            project, self.training_controls["batch_size"].value(),
            self.training_controls["caption_policy"].currentData(), overrides=overrides, parent=self,
        )

        def finish(_result):
            target = dialog.selected_entry_id
            dialog.deleteLater()
            if self.project is project and target is not None:
                for row in range(self.images.count()):
                    item = self.images.item(row)
                    if item.data(Qt.ItemDataRole.UserRole) == target:
                        self.images.setCurrentRow(row, QItemSelectionModel.SelectionFlag.ClearAndSelect)
                        self.images.scrollToItem(item)
                        break

        dialog.finished.connect(finish)
        dialog.open()

    def finalize(self):
        if not self.project or not self.project.entries:
            self.error("Import and caption images before finalizing.")
            return
        if not self.save_caption():
            return
        if self.project.incomplete_captions():
            self._warn_incomplete_captions()
            return
        if self.local_counter is None:
            self.error("Choose the local Diffusers base model and wait for its exact tokenizers before finalizing.")
            return
        counter = self.local_counter
        def work(task):
            return self.project.finalize_buckets_in_project(counter)
        def done(paths):
            self.project_dataset_button.setEnabled(True)
            self._select_project_dataset(paths[0])
            self._suggest_run()
            count = len(paths)
            label = "dataset" if count == 1 else "datasets"
            if self.save_settings():
                self.status.setText(f"Finalized {count} bucket {label} in {paths[0].parent.name}. Selected {paths[0].name} for training.")
        self.run_task("Verifying images and captions and exporting separate buckets…", work, done, cancellable=False)

    def training_config(self):
        values = {key: value for form in self.training_forms for key, value in form.values().items()}
        return TrainingConfig.from_dict(values)

    def track_resume_value(self, _):
        field = self.training_controls["resume_from"]
        if not field.edit.isModified():
            self._committed_resume = field.value()
            self.refresh_checkpoint_steps()

    def finish_resume_edit(self):
        field = self.training_controls["resume_from"]
        if field.edit.isModified():
            field.edit.setModified(False)
            previous = self._committed_resume
            self._committed_resume = field.value()
            self.refresh_checkpoint_steps()
            self.load_resume_selection(field.value(), previous)

    def load_resume_selection(self, checkpoint, previous_resume):
        if not self.save_caption():
            return
        if not checkpoint:
            self.refresh_checkpoint_steps()
            return
        run = checkpoint_run_folder(checkpoint)
        resume = self.training_controls["resume_from"]
        try:
            if run is None:
                run = Path(checkpoint).expanduser()
                checkpoints = run / "checkpoints"
                if not (checkpoints.exists() or checkpoints.is_symlink() or (run / "training-config.json").is_file()):
                    return
                checkpoints = run_checkpoints(run)
                if not checkpoints:
                    resume.set_value(previous_resume)
                    self.status.setText("No completed checkpoints found in the selected run.")
                    return
                checkpoint = str(checkpoints[0][1])
                resume.set_value(checkpoint)
            elif not has_checkpoint_metadata(Path(checkpoint).expanduser()):
                return
        except (OSError, RuntimeError, ValueError) as exc:
            resume.set_value(previous_resume)
            self.status.setText(f"Could not read the selected checkpoint or run. {exc}")
            return
        try:
            settings_path = run.expanduser() / "training-config.json"
            if settings_path.is_symlink() or not settings_path.is_file():
                raise ValueError("The run has no regular training settings file.")
            config = TrainingConfig.load(settings_path)
            config.resume_from = checkpoint
            config.output_dir = str(run)
            errors = config.validate()
            if errors:
                raise ValueError(errors[0])
        except (OSError, RuntimeError, ValueError, OverflowError) as exc:
            self._suggested_branch_outputs.pop(self._training_mode, None)
            self.training_controls["output_dir"].set_value(run)
            self.refresh_checkpoint_steps()
            self.status.setText(f"Run output selected. Could not load training-config.json. {exc}")
            return

        self._suggested_branch_outputs.pop(config.mode, None)
        self._select_training_mode(config.mode, config.to_dict(), previous_resume=previous_resume)
        self.request_token_count()
        self.status.setText("Saved training settings loaded. You can change Run output before starting.")

    def refresh_checkpoint_steps(self):
        resume = self.training_controls["resume_from"].value()
        run = checkpoint_run_folder(resume)
        entries = []
        selected = ""
        if run is not None:
            try:
                selected = str(Path(resume).expanduser())
                entries = run_checkpoints(run.expanduser())
            except (OSError, RuntimeError, ValueError):
                pass
        picker = self.checkpoint_step
        with QSignalBlocker(picker):
            picker.clear()
            for row, (step, checkpoint) in enumerate(entries):
                label = f"Step {step:,}" if row else f"Step {step:,} (latest)"
                picker.addItem(label, str(checkpoint))
            index = picker.findData(selected)
            picker.setCurrentIndex(index)
        self._checkpoint_form_layout.setRowVisible(picker, index >= 0)
        self.sync_saved_run(run if index >= 0 else None)

    def refresh_saved_runs(self):
        runs = []
        if self.project:
            try:
                runs = saved_project_runs(self.project)
            except OSError:
                pass
        with QSignalBlocker(self.saved_runs):
            self.saved_runs.clear()
            self.saved_runs.addItem("Choose a project run…" if runs else "No saved runs with checkpoints")
            methods = {"lora": "LoRA", "full": "Full Fine-Tune"}
            for run in runs:
                method = methods.get(run.mode, "Unknown method")
                label = f"{run.path.name} · {method} · Step {run.latest_step:,}"
                self.saved_runs.addItem(label, str(run.path))
        self.saved_runs.setEnabled(bool(runs))
        self._checkpoint_form_layout.setRowVisible(self.saved_runs, self.project is not None)
        self.sync_saved_run(checkpoint_run_folder(self.training_controls["resume_from"].value()))

    def sync_saved_run(self, run):
        index = -1
        if run is not None:
            try:
                index = self.saved_runs.findData(os.path.abspath(run.expanduser()))
            except (OSError, RuntimeError, ValueError):
                pass
        with QSignalBlocker(self.saved_runs):
            self.saved_runs.setCurrentIndex(max(index, 0))

    def select_saved_run(self, index):
        run = self.saved_runs.itemData(index)
        if run is not None:
            self.load_resume_selection(run, self._committed_resume)
        self.sync_saved_run(checkpoint_run_folder(self.training_controls["resume_from"].value()))
        if run is not None and self.saved_runs.currentData() != run:
            self.refresh_saved_runs()

    def clear_suggested_branch_output(self, *_):
        self._suggested_branch_outputs.pop(self._training_mode, None)

    def select_checkpoint_step(self, index):
        if index < 0:
            return
        picker = self.checkpoint_step
        checkpoint = Path(picker.itemData(index))
        run = checkpoint.parent.parent
        output = self.training_controls["output_dir"]
        suggested = self._suggested_branch_outputs.get(self._training_mode)
        try:
            if not has_checkpoint_metadata(checkpoint):
                self.refresh_checkpoint_steps()
                self.status.setText("The selected checkpoint is no longer available.")
                return
            if index == 0 and output.value() == suggested:
                output.set_value(run)
            elif index > 0 and output.value() and Path(output.value()).expanduser().resolve() == run.resolve():
                branch = self._unused_branch_output(run)
                output.set_value(branch)
                self._suggested_branch_outputs[self._training_mode] = str(branch)
        except (OSError, RuntimeError, ValueError) as exc:
            self.refresh_checkpoint_steps()
            self.status.setText(f"Could not select the checkpoint. {exc}")
            return
        self.training_controls["resume_from"].set_value(checkpoint)
        if index > 0 and output.value() == self._suggested_branch_outputs.get(self._training_mode):
            self.status.setText("Older checkpoint selected. A new Run output was suggested.")
        else:
            self.status.setText(f"{checkpoint.name} selected.")

    def _unused_branch_output(self, run):
        base = f"{run.name}-branch"
        if len(os.fsencode(base)) > 240:
            base = "Run-branch"
        reserved = {Path(os.path.abspath(os.path.expanduser(profile["output_dir"])))
                    for profile in self._training_mode_profiles.values() if profile.get("output_dir")}
        candidate = run.with_name(base)
        number = 2
        while candidate.absolute() in reserved or candidate.exists() or candidate.is_symlink():
            candidate = run.with_name(f"{base}-{number}")
            number += 1
        return candidate

    def training_mode_changed(self, mode):
        profile = self._training_mode_profiles.get(mode, {})
        values = self._training_preset(mode) | profile | self._shared_training_values(self.training_config().to_dict())
        self._select_training_mode(mode, values)
        if "output_dir" not in profile:
            self._suggest_run()
        label = "LoRA" if mode == "lora" else "Full fine-tune"
        self.status.setText(f"{label} training settings selected.")

    def _training_preset(self, mode):
        return self._training_defaults | fast_training_settings(mode) | {
            "mode": mode, "learning_rate": DEFAULT_UNET_LEARNING_RATES[mode],
        }

    @staticmethod
    def _shared_training_values(current):
        return {name: current[name] for name in SHARED_TRAINING_FIELDS}

    def _select_training_mode(self, mode, values, *, previous_resume=None):
        if mode != self._training_mode:
            current = self.training_config().to_dict()
            if previous_resume is not None:
                current["resume_from"] = previous_resume
            self._training_mode_profiles[self._training_mode] = {
                name: value for name, value in current.items()
                if name != "mode" and name not in SHARED_TRAINING_FIELDS
            }
        self._training_mode_profiles.pop(mode, None)
        self._set_project_training_values(values)

    def apply_fast_training_defaults(self):
        mode = self.training_controls["mode"].currentText()
        values = fast_training_settings(mode)
        for form in self.training_forms:
            form.set_values(values)
        if self.save_project_training_form():
            profile = "Fast full fine-tune settings applied with paged 8-bit AdamW." if mode == "full" else (
                "Fast LoRA settings applied with fused GPU AdamW."
            )
            self.status.setText(f"{profile} Learning rates and steps kept.")

    def load_recipe(self):
        if not self.save_caption():
            return
        path, _ = file_dialogs.get_open_file_name(self, "Load training recipe", "", "JSON (*.json)", options=FILE_DIALOG_OPTIONS)
        if path:
            try:
                config = TrainingConfig.load(path)
                self._suggested_branch_outputs.pop(config.mode, None)
                self._select_training_mode(config.mode, config.to_dict())
                self.request_token_count()
            except Exception as exc:
                self.error(str(exc))

    def save_recipe(self):
        path, _ = file_dialogs.get_save_file_name(self, "Save training recipe", "recipe.json", "JSON (*.json)", options=FILE_DIALOG_OPTIONS)
        if path:
            try:
                self.training_config().save(path)
            except Exception as exc:
                self.error(str(exc))

    def check_training(self):
        if self.local_counter is None:
            self.error("Load both SDXL tokenizers before checking the training dataset.")
            return
        config = self.training_config()
        counter = self.local_counter
        self.run_task("Checking dataset integrity and training configuration…", lambda task: preflight(config, counter=counter),
                      lambda result: self.logs.setPlainText("\n".join([*("ERROR: " + e for e in result.errors), *result.warnings, f"Disk estimate: {result.estimated_disk_gib:.1f} GiB", "Configuration valid. Runtime/GPU are checked when training starts." if result.ok else "Resolve the errors above."])), cancellable=False)

    def train(self):
        config = self.training_config()
        errors = config.validate()
        if errors:
            self.error("\n".join(errors))
            return
        if not self.save_settings():
            return
        path = config_dir() / "launches" / f"{uuid.uuid4().hex}.json"
        if self.project:
            logs = self.project.root / "logs"
            launch_dir = logs / "launches"
            if logs.is_symlink() or launch_dir.is_symlink():
                self.error("Project logs folders must not be symbolic links.")
                return
            path = launch_dir / f"{uuid.uuid4().hex}.json"
        atomic_json(path, config.to_dict())
        self.logs.clear()
        self._completed_training = False
        self.gpu_status.setText("GPU: starting monitor…" if config.monitor_gpu else "GPU monitoring disabled.")
        self.system_memory_status.setText("System memory: starting monitor…" if config.monitor_gpu else "System memory monitoring disabled.")
        self.phase_status.setText("Step timings will appear after an optimizer update." if config.profile_phases else "Phase timings disabled.")
        self.training_progress.setRange(0, config.max_steps)
        self.training_progress.setValue(0)
        self.run_process(["-m", "sdxl_trainer.training.worker", "--config", str(path)], "Training: validating local runtime…", self.logs)

    def run_process(self, arguments, description, output):
        if self.task or self.process:
            return
        self.busy(True, description)
        self.process_output = output
        self.process_buffer = ""
        process = QProcess(self)
        self.process = process
        process.setProcessEnvironment(self.process_environment())
        process.readyReadStandardOutput.connect(self.read_process)
        process.readyReadStandardError.connect(lambda: output.appendPlainText(bytes(process.readAllStandardError()).decode("utf-8", errors="replace")))
        process.errorOccurred.connect(self.process_error)
        process.finished.connect(self.process_finished)
        process.start(self.runtime.value(), arguments)

    def process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.process_output.appendPlainText("Could not run selected Python executable. Check Models & runtime.")
            self.process_finished(-1)

    def read_process(self):
        if self.process is None:
            return
        self.process_buffer += bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        while "\n" in self.process_buffer:
            line, self.process_buffer = self.process_buffer.split("\n", 1)
            try:
                event = json.loads(line)
            except ValueError:
                self.process_output.appendPlainText(line)
                continue
            if isinstance(event, dict) and event.get("type") == "gpu":
                if event.get("available"):
                    used = event.get("memory_used_mib")
                    total = event.get("memory_total_mib")
                    utilization = event.get("utilization_percent")
                    memory = f"{used / 1024:.1f} / {total / 1024:.1f} GiB" if isinstance(used, (int, float)) and isinstance(total, (int, float)) else "—"
                    percent = f"{utilization:.0f}%" if isinstance(utilization, (int, float)) else "—"
                    self.gpu_status.setText(f"GPU: {event.get('device_name') or 'NVIDIA'} · utilization {percent} · VRAM {memory}")
                else:
                    self.gpu_status.setText("GPU monitoring unavailable: " + str(event.get("reason", "NVIDIA metrics unavailable"))[:120])
                system = event.get("system_memory")
                if isinstance(system, dict):
                    def gib(value):
                        return f"{value / 1024:.1f} GiB" if isinstance(value, (int, float)) else "—"
                    swap_used = system.get("swap_used_mib")
                    swap_total = system.get("swap_total_mib")
                    swap = f"{swap_used / 1024:.1f} / {swap_total / 1024:.1f} GiB" if isinstance(swap_used, (int, float)) and isinstance(swap_total, (int, float)) else "—"
                    self.system_memory_status.setText(f"Available RAM: {gib(system.get('mem_available_mib'))} · system swap: {swap} · worker swap: {gib(system.get('process_swap_mib'))}")
                continue
            self.process_output.appendPlainText(json.dumps(event, ensure_ascii=False))
            if isinstance(event, dict):
                if event.get("type") == "telemetry":
                    self.show_step_metrics(event)
                    continue
                if event.get("type") == "progress":
                    self.training_progress.setValue(int(event.get("step", 0)))
                    self.status.setText(f"Step {event.get('step')} · loss {event.get('loss', '—')}")
                    metrics = event.get("metrics")
                    if isinstance(metrics, dict):
                        self.show_step_metrics(metrics)
                elif event.get("type") == "complete":
                    path = event.get("output_dir") or event.get("path")
                    if path and (Path(path) / "model_index.json").is_file():
                        self.export_model.set_value(path)
                        self._completed_training = True
                elif event.get("message"):
                    self.status.setText(str(event["message"])[:180])

    def show_step_metrics(self, metrics):
        phases = metrics.get("phase_wall_seconds") or {}
        parts = [f"{name.replace('_', ' ')} {value:.1f}s" for name, value in phases.items() if isinstance(value, (int, float))]
        total = metrics.get("step_seconds")
        if isinstance(total, (int, float)):
            parts.insert(0, f"step {total:.1f}s")
        if parts:
            self.phase_status.setText("Timings (wall time; GPU work may overlap): " + " · ".join(parts))

    def process_finished(self, code, *_):
        process = self.process
        self.process = None
        if code == 0 and self._completed_training and self.project:
            output = self.training_controls["output_dir"]
            if self._inside_project(output.value(), self.project.root / "runs"):
                output.set_value("")
                self._suggest_run()
                self.save_settings()
        self._completed_training = False
        self.refresh_saved_runs()
        self.refresh_checkpoint_steps()
        self.busy(False, "Task completed." if code == 0 else f"Task exited with code {code}. See the log for details.")
        if process:
            process.deleteLater()

    def export_checkpoint(self):
        source, target = self.export_model.value(), self.export_output.value()
        if not source or not target:
            self.error("Choose the trained Diffusers folder and a new .safetensors output file.")
            return
        self.navigation.setCurrentRow(2)
        self.run_process(["-m", "sdxl_trainer.training.export", "--model_path", source, "--output_path", target], "Exporting merged checkpoint…", self.logs)

    def diagnose(self):
        self.runtime_info.clear()
        self.run_process(["-m", "sdxl_trainer.runtime", "diagnose"], "Inspecting local Python runtime…", self.runtime_info)

    def inspect_repository(self):
        from .downloader import HuggingFaceDownloader
        repo, token = self.repo.text(), self.hf_token.text() or None
        self.run_task("Connecting to Hugging Face to inspect selected repository…", lambda task: HuggingFaceDownloader(True, token).inspect(repo, cancel_event=task.cancel), self.show_repository)

    def show_repository(self, snapshot):
        from .downloader import PRESETS
        self.snapshot = snapshot
        self.remote_files.clear()
        index = self.preset.currentIndex()
        preset = PRESETS[index] if index < len(PRESETS) and PRESETS[index]["repo_id"] == snapshot.repo_id else {}
        wanted = {value for value in (set(preset.get("filenames", [])) |
                                      {preset.get("model_filename"), preset.get("mmproj_filename")}) if value}
        available = {remote.path for remote in snapshot.files}
        for remote in snapshot.files:
            item = QListWidgetItem(f"{remote.path}    {remote.size / 2**30:.3f} GiB")
            item.setData(Qt.ItemDataRole.UserRole, remote.path)
            self.remote_files.addItem(item)
            item.setSelected(remote.path in wanted)
        missing = sorted(wanted - available)
        message = f"{snapshot.repo_id} · pinned revision {snapshot.revision}"
        if missing:
            message += "\nPreset files not found in this repository: " + ", ".join(missing)
        self.download_info.setText(message)
        self.status.setText("Preset incomplete; review the missing files and selection." if missing else
                            "Repository inspected. Review selection, then download explicitly.")

    def download_selected(self):
        from .downloader import HuggingFaceDownloader, PRESETS, model_library_destination
        if self.snapshot is None:
            self.error("Inspect the repository first.")
            return
        filenames = [item.data(Qt.ItemDataRole.UserRole) for item in self.remote_files.selectedItems()]
        if not filenames or not self.download_dir.value():
            self.error("Select files and a local model library folder.")
            return
        snapshot = self.snapshot
        index = self.preset.currentIndex()
        preset = PRESETS[index] if index < len(PRESETS) and PRESETS[index]["repo_id"] == snapshot.repo_id else {}
        destination = model_library_destination(self.download_dir.value(), snapshot.repo_id, preset)
        token = self.hf_token.text() or None
        def work(task):
            def progress(filename, done, total):
                task.progress.emit(f"Downloading {filename}: {done / 2**30:.2f} / {total / 2**30:.2f} GiB")
            return HuggingFaceDownloader(True, token).download(snapshot, filenames, destination, progress=progress, cancel_event=task.cancel)
        def complete(paths):
            self.hf_token.clear()
            for path in paths:
                if str(path).endswith(".gguf"):
                    key = "mmproj_path" if "mmproj" in Path(path).name.lower() else "model_path"
                    self.shared_caption_paths[key].set_value(path)
                    if self.project:
                        self.caption_form.controls[key].set_value(path)
            if (destination / "model_index.json").is_file():
                self.model_field.set_value(destination)
                self.shared_training_model.controls["model_path"].set_value(destination)
                if preset.get("kind") == "sdxl" and all((destination / name).is_file() for name in preset.get("filenames", [])):
                    self.training_controls["model_variant"].setCurrentText(preset["model_variant"])
                    self.shared_training_model.controls["model_variant"].setCurrentText(preset["model_variant"])
            self.save_settings()
            self.status.setText(f"Downloaded and verified {len(paths)} files. Local model paths selected.")
        self.run_task("Downloading only the files you selected…", work, complete)

    def cancel_task(self):
        if self.task:
            self.task.cancel.set()
            self.status.setText("Cancelling… current operation will stop safely.")
        elif self.process and self.process.processId():
            os.kill(self.process.processId(), signal.SIGINT)
            self.status.setText("Stop requested. Training saves a resumable checkpoint at the next optimizer boundary.")
        self.cancel_button.setEnabled(False)

    def closeEvent(self, event: QCloseEvent):
        if self.task or self.process:
            self.error("A task is still running. Use Cancel Task and let it finish before closing.")
            event.ignore()
            return
        if not self.save_caption() or not self.save_settings():
            event.ignore()
            return
        self.stop_tokens()
        self.checker.close()
        self.caption_suggestions.refresh(None)
        event.accept()


def main():
    os.environ.update({name: value for name, value in offline_environment().items() if name in
                       {"HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK", "TOKENIZERS_PARALLELISM"}})
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs, True)
    app = QApplication(sys.argv)
    apply_theme(app)
    app.setApplicationName("SDXL-Trainer")
    app.setOrganizationName("SDXL-Trainer")
    app.setDesktopFileName("sdxl-trainer")
    # Keep two desktop instances from concurrently modifying the same draft/run.
    data_dir().mkdir(parents=True, exist_ok=True)
    instance_lock = QLockFile(str(data_dir() / "desktop.lock"))
    if not instance_lock.tryLock(100):
        QMessageBox.information(None, "SDXL-Trainer", "SDXL-Trainer is already running. Use its existing window.")
        return 0
    window = Window()
    window.show()
    return app.exec()
