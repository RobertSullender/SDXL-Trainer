"""Caption locks protect persistent draft text through every app editing path."""
import json
from pathlib import Path

from caption_samples import paired
from PIL import Image
import pytest

from sdxl_trainer import dataset
from sdxl_trainer.dataset import ApprovedCrop, DatasetProject, verify_finalized
from sdxl_trainer.project_remove import remove_images
from sdxl_trainer.tokens import TokenCounter
from test_tokens import Tokenizer


def make_project(tmp_path, count=3):
    originals = tmp_path / "originals"
    originals.mkdir()
    for index in range(count):
        image = Image.new("RGB", (1200, 900), (40 + index * 30, 80, 150))
        image.save(originals / f"Source-{index}.png")
    project = DatasetProject.create(tmp_path / "draft")
    project.caption_counter = TokenCounter(Tokenizer(), Tokenizer())
    sources = project.scan_crop_sources([originals])
    project.import_images([originals])
    return project, sources


def snapshot(project):
    return {path.relative_to(project.root): path.read_bytes()
            for path in project.root.rglob("*") if path.is_file()}


def test_caption_lock_persists_without_changing_text_or_incomplete_review_status(tmp_path):
    project, _ = make_project(tmp_path, 1)
    project.save_generated_caption(1, paired("A useful draft"), "Context full")
    caption = project.image_dir / "Img-1.txt"
    before = caption.read_bytes()
    project.set_caption_locked(1, True)
    assert caption.read_bytes() == before
    assert project.entries[0].caption_incomplete_reason == "Context full"
    reopened = DatasetProject.open(project.root)
    assert reopened.entries[0].caption_locked is True
    reopened.set_caption_locked(1, False)
    reopened.save_caption(1, paired("An edited useful draft"))
    assert reopened.caption_body(1) == "An edited useful draft"
    assert not reopened.entries[0].caption_incomplete_reason
    assert not DatasetProject.open(project.root).entries[0].caption_locked


@pytest.mark.parametrize("locked", [True, False])
def test_caption_lock_metadata_failure_rolls_back_memory_and_file(tmp_path, monkeypatch, locked):
    project, _ = make_project(tmp_path, 1)
    project.save_caption(1, paired("A valid caption"))
    project.set_caption_locked(1, not locked)
    before = snapshot(project)
    def fail_save():
        raise OSError("simulated metadata failure")
    monkeypatch.setattr(project, "save", fail_save)
    with pytest.raises(OSError, match="metadata failure"):
        project.set_caption_locked(1, locked)
    assert project.entries[0].caption_locked is not locked
    assert snapshot(project) == before


@pytest.mark.parametrize("value", [0, 1, "true", None, []])
def test_caption_lock_requires_a_boolean_and_rejects_bad_saved_metadata(tmp_path, value):
    project, _ = make_project(tmp_path, 1)
    before = snapshot(project)
    with pytest.raises(ValueError, match="true or false"):
        project.set_caption_locked(1, value)
    assert snapshot(project) == before
    manifest = project.root / "project.json"
    data = json.loads(manifest.read_text())
    data["entries"][0]["caption_locked"] = value
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="true or false"):
        DatasetProject.open(project.root)


def test_older_project_missing_lock_field_opens_unlocked_without_rewriting_it(tmp_path):
    project, _ = make_project(tmp_path, 1)
    manifest = project.root / "project.json"
    data = json.loads(manifest.read_text())
    data["entries"][0].pop("caption_locked")
    manifest.write_text(json.dumps(data))
    before = snapshot(project)
    reopened = DatasetProject.open(project.root)
    assert reopened.entries[0].caption_locked is False
    assert snapshot(project) == before


def test_locked_manual_caption_allows_unchanged_autosave_and_blocks_changes(tmp_path):
    project, _ = make_project(tmp_path, 1)
    project.save_generated_caption(1, paired("Keep this wording"), "Review pending")
    project.set_caption_locked(1, True)
    before = snapshot(project)
    project.save_caption(1, paired("Keep this wording"))
    assert snapshot(project) == before
    with pytest.raises(ValueError, match="Unlock.*before editing"):
        project.save_caption(1, paired("Accidental replacement"))
    assert snapshot(project) == before
    assert project.entries[0].caption_incomplete_reason == "Review pending"


@pytest.mark.parametrize("text,reason", [("Replacement", ""), ("Keep this wording", "New incomplete status")])
def test_locked_generated_caption_rejects_text_and_status_updates(tmp_path, text, reason):
    project, _ = make_project(tmp_path, 1)
    project.save_generated_caption(1, paired("Keep this wording"), "Original warning")
    project.set_caption_locked(1, True)
    before = snapshot(project)
    with pytest.raises(ValueError, match="Unlock.*generating or refining"):
        project.save_generated_caption(1, paired(text), reason)
    assert snapshot(project) == before
    assert project.entries[0].caption_incomplete_reason == "Original warning"


@pytest.mark.parametrize("operation,expected_count", [
    ("set", 2), ("prepend", 2), ("append", 2), ("empty", 1), ("clear", 1),
])
def test_bulk_edits_skip_locked_captions_before_reading_or_editing_them(
        tmp_path, monkeypatch, operation, expected_count):
    project, _ = make_project(tmp_path)
    project.save_generated_caption(1, paired("Locked words"), "Locked partial warning")
    project.save_caption(2, paired("Editable words"))
    project.set_caption_locked(1, True)
    locked_path = project.image_dir / "Img-1.txt"
    before = locked_path.read_bytes()
    original_read = dataset._read_caption_file
    def guarded_read(path, *args, **kwargs):
        if path == locked_path:
            pytest.fail("Bulk caption edits must not read a locked caption")
        return original_read(path, *args, **kwargs)
    monkeypatch.setattr(dataset, "_read_caption_file", guarded_read)
    if operation == "clear":
        count = project.clear_captions([1, 2, 3])
    else:
        count = project.apply_bulk_caption("New text", prepend=operation == "prepend",
            append=operation == "append", only_empty=operation == "empty")
    assert count == expected_count
    assert locked_path.read_bytes() == before
    assert project.entries[0].caption_incomplete_reason == "Locked partial warning"


@pytest.mark.parametrize("description,tags", [("", ""), ("A", ""), (" ", "Tag")])
def test_lock_requires_two_nonblank_fields(tmp_path, description, tags):
    project, _ = make_project(tmp_path, 1)
    project.save_caption(1, paired(description, tags))
    with pytest.raises(ValueError, match="Fill both"):
        project.set_caption_locked(1, True)
    assert not DatasetProject.open(project.root).entries[0].caption_locked


def test_lock_needs_exact_counts_and_explicit_trim_permission(tmp_path):
    project, _ = make_project(tmp_path, 1)
    project.save_generated_bodies(1, {"description": "A " * 40, "tags": "T"}, "Description: Context full")
    original = snapshot(project)
    project.caption_counter = None
    with pytest.raises(ValueError, match="Load both SDXL tokenizers"):
        project.set_caption_locked(1, True)
    project.caption_counter = TokenCounter(Tokenizer(), Tokenizer(2))
    with pytest.raises(dataset.CaptionTrimRequired, match=r"CLIP-L 42/77 · CLIP-G 82/77"):
        project.set_caption_locked(1, True)
    assert snapshot(project) == original
    project.set_caption_locked(1, True, approve_trim=True)
    reopened = DatasetProject.open(project.root)
    assert reopened.entries[0].caption_locked
    assert reopened.entries[0].caption_incomplete_reason == "Description: Context full"
    assert reopened.caption_body(1, "description").split() == ["A"] * 37
    assert reopened.caption_body(1, "tags") == "T"


@pytest.mark.parametrize("failure", ["stage", "metadata", "publish"])
def test_lock_and_trim_roll_back_together(tmp_path, monkeypatch, failure):
    project, _ = make_project(tmp_path, 1)
    project.save_caption(1, paired("A " * 90, "T " * 120))
    original = snapshot(project)
    def fail(*args):
        raise OSError("failed to save")
    if failure == "stage":
        monkeypatch.setattr(dataset, "_atomic_text", fail)
    elif failure == "metadata":
        monkeypatch.setattr(project, "save", fail)
    else:
        replace = dataset.os.replace
        def fail_publishing(src, dst):
            if Path(dst) == project.image_dir / "Img-1.txt":
                assert DatasetProject.open(project.root).entries[0].caption_locked
                fail()
            return replace(src, dst)
        monkeypatch.setattr(dataset.os, "replace", fail_publishing)
    with pytest.raises(OSError, match="failed to save"):
        project.set_caption_locked(1, True, approve_trim=True)
    assert snapshot(project) == original
    assert not project.entries[0].caption_locked
    assert not list(project.root.glob(".lock-caption-*"))


def test_all_locked_bulk_targets_are_a_noop_without_counter_or_file_changes(tmp_path):
    project, _ = make_project(tmp_path, 2)
    for entry in project.entries:
        project.save_caption(entry.id, paired("Completed caption"))
        project.set_caption_locked(entry.id, True)
    before = snapshot(project)
    assert project.clear_captions([1, 2]) == 0
    assert project.apply_bulk_caption("Replacement") == 0
    assert snapshot(project) == before


def test_locked_recrop_stops_before_source_or_caption_preparation(tmp_path, monkeypatch):
    project, sources = make_project(tmp_path, 1)
    project.save_caption(1, paired("Keep completed caption"))
    project.set_caption_locked(1, True)
    before = snapshot(project)
    def forbidden(*args, **kwargs):
        pytest.fail("Locked re-crop must not prepare source image or caption")
    monkeypatch.setattr(dataset, "_prepare_image", forbidden)
    monkeypatch.setattr(dataset, "_read_caption_sidecar", forbidden)
    with pytest.raises(ValueError, match="Unlock.*re-cropping"):
        project.recrop_image(1, ApprovedCrop(sources[0], (0, 0, 1000, 800)))
    assert snapshot(project) == before
    assert not list(project.root.glob(".recrop-*"))


def test_lock_follows_surviving_image_when_draft_numbers_change(tmp_path):
    project, _ = make_project(tmp_path)
    project.save_caption(3, paired("Locked survivor"))
    project.set_caption_locked(3, True)
    original_hash = project.entries[2].image_sha256
    remove_images(project, [1, 2])
    reopened = DatasetProject.open(project.root)
    assert reopened.entries[0].id == 1 and reopened.entries[0].image_sha256 == original_hash
    assert reopened.entries[0].caption_locked is True
    assert reopened.caption_body(1) == "Locked survivor"


def test_finalization_uses_locked_captions_but_excludes_draft_lock_metadata(tmp_path):
    project, _ = make_project(tmp_path, 1)
    project.save_caption(1, paired("A completed caption"))
    project.set_caption_locked(1, True)
    export = project.finalize(tmp_path / "finalized", TokenCounter(Tokenizer(), Tokenizer()))
    verify_finalized(export)
    assert (export / "Img-1.txt").read_text() == paired("A completed caption")
    assert "caption_locked" not in (export / "manifest.json").read_text()
    assert DatasetProject.open(project.root).entries[0].caption_locked is True
