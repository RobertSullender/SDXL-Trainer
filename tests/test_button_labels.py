"""Action buttons use title case, with Browse as the single ellipsis exception."""
import re

from PySide6.QtWidgets import QAbstractButton

from sdxl_trainer.crop_review import CropReviewDialog
from test_crop_review import _saved_review
from test_ui import qt_app, window


def assert_button_labels(widget):
    for button in widget.findChildren(QAbstractButton):
        label = button.text()
        if not label or label == "Browse…":
            continue
        assert not label.endswith(("...", "…")), label
        minor_words = {"a", "an", "and", "as", "at", "but", "by", "for", "from", "in", "of", "on", "or", "the", "to", "with"}
        words = re.findall(r"[A-Za-z]+", label.replace("(s)", ""))
        for i, word in enumerate(words):
            assert word[0].isupper() or (0 < i < len(words) - 1 and word in minor_words), label


def test_main_pages_and_bulk_action_buttons(window):
    assert_button_labels(window)
    for section in (0, 1):
        window.caption_tabs.setCurrentIndex(section)
        for operation in range(window.bulk_operation.count()):
            window.bulk_operation.setCurrentIndex(operation)
            assert_button_labels(window)


def test_crop_review_buttons(qt_app, tmp_path):
    _project, sources, _state = _saved_review(tmp_path, count=1)
    dialog = CropReviewDialog(sources, "crop", "#000000", allow_upscale=True,
                              save_callback=lambda state: None)
    try:
        assert_button_labels(dialog)
    finally:
        dialog.close()
