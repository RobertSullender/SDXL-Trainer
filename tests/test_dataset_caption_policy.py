"""Strict caption policies protect every dataset mutation and sealed export."""
import hashlib
import json
import os

from PIL import Image
import pytest

from sdxl_trainer import dataset
from sdxl_trainer.caption_policy import POLICY_VERSION, parse_caption
from sdxl_trainer.dataset import ApprovedCrop, DatasetProject, load_training_dataset, verify_finalized
from sdxl_trainer.tokens import TokenCounter


class WordTokenizer:
    model_max_length = 77

    def __call__(self, text, **kwargs):
        return {"input_ids": [0, *range(len(text.split())), 1]}


@pytest.fixture
def counter():
    return TokenCounter(WordTokenizer(), WordTokenizer())


def project_with_images(tmp_path, counter, policy="both", count=2):
    project = DatasetProject.create(tmp_path / "Project")
    project.caption_counter = counter
    project.change_caption_policy(policy)
    originals = tmp_path / "originals"
    originals.mkdir()
    sources = []
    for number in range(count):
        source = originals / f"source-{number}.png"
        Image.new("RGB", (1200, 1200) if number % 2 == 0 else (1600, 1000), "blue").save(source)
        sources.append(source)
    project.import_images(sources)
    return project, sources


def snapshot(project):
    return {str(path.relative_to(project.root)): path.read_bytes()
            for path in project.root.rglob("*") if path.is_file()}


def test_legacy_standard_draft_opens_without_conversion_and_preserves_original_text(tmp_path, counter):
    project, _ = project_with_images(tmp_path, counter, count=2)
    manifest_path = project.root / "project.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["caption_policy"] = "standard"
    manifest_path.write_text(json.dumps(manifest))
    for entry in project.entries:
        (project.image_dir / entry.caption).write_text(f"Legacy caption {entry.id}.")
    before = snapshot(project)
    reopened = DatasetProject.open(project.root)
    assert snapshot(reopened) == before
    assert reopened.caption_policy == "both" and reopened.caption_body(1, "description") == "Legacy caption 1."
    assert not reopened.caption_body(1, "tags")
    with pytest.raises(ValueError, match="Tags section is empty"):
        reopened.finalize_in_project(counter)
    reopened.save_caption_body(1, "tags", "Blue")
    reopened.caption_counter = counter
    reopened.set_caption_locked(1, True)
    reopened = DatasetProject.open(project.root)
    assert reopened.caption_body(1, "tags") == "Blue"
    assert reopened.entries[0].caption_locked
    assert reopened.caption_body(2, "description") == "Legacy caption 2."
    assert (reopened.image_dir / "Img-2.txt").read_text() == "Legacy caption 2."


@pytest.mark.parametrize("review", [True, False])
@pytest.mark.parametrize("input_kind", ["files", "folder"])
def test_mixed_folder_imports_all_images_and_preserves_complete_recognized_pairs(tmp_path, counter, review, input_kind):
    originals = tmp_path / "sources"
    originals.mkdir()
    source = originals / "01.png"
    Image.new("RGB", (1024, 1024), "blue").save(source)
    invalid = originals / "02.jpg"
    Image.new("RGB", (1216, 832), "yellow").save(invalid)
    source_text = "**Description**\n" + "d " * 85 + "\n\n**Tags**\n" + "t " * 88
    source.with_suffix(".txt").write_text(source_text)
    invalid.with_suffix(".txt").write_text("**Description**\nMissing Tags")
    inputs = [source, invalid] if input_kind == "files" else [originals]
    project = DatasetProject.create(tmp_path / "draft")
    project.caption_counter = counter
    if review:
        crops = [ApprovedCrop(row, (0, 0, *row.size)) for row in project.scan_crop_sources(inputs)]
        added = project.import_approved_crops(crops)
    else:
        added = project.import_images(inputs)
    assert [row.id for row in added] == [1, 2]
    assert project.caption_body(1, "description").split() == ["d"] * 85
    assert project.caption_body(1, "tags").split() == ["t"] * 88
    assert project.caption_body(2, "description") == project.caption_body(2, "tags") == ""
    assert source.with_suffix(".txt").read_text() == source_text


def test_import_waits_only_for_usable_text_and_resolves_counter_once_per_batch(tmp_path, counter):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    paths = [source_dir / f"{index}.jpg" for index in range(5)]
    for path in paths:
        Image.new("RGB", (64, 64)).save(path)
    paths[1].with_suffix(".txt").write_text("**Description**\nMissing tags header")
    paths[2].with_suffix(".txt").write_text("**Description**\n\n**Tags**\n")
    project = DatasetProject.create(tmp_path / "draft")
    def unavailable():
        raise RuntimeError("tokenizer unavailable")

    project.import_images(paths[:3], get_caption_counter=unavailable)
    for path in paths[3:]:
        path.with_suffix(".txt").write_text("**Description**\nA square\n\n**Tags**\nSquare")
    before = snapshot(project)
    with pytest.raises(RuntimeError, match="tokenizer unavailable"):
        project.import_images(paths, get_caption_counter=unavailable)
    assert snapshot(project) == before
    calls = []
    def ready():
        calls.append(True)
        return counter

    added = project.import_images(paths[3:], get_caption_counter=ready)
    assert len(calls) == 1
    assert [e.id for e in added] == [4, 5]
    assert all(project.caption_body(e.id, "description") == "A square" and
               project.caption_body(e.id, "tags") == "Square" for e in added)


@pytest.mark.parametrize("kind", ["directory", "symlink", "fifo", "unreadable"])
def test_unusable_sidecar_leaves_an_editable_image(tmp_path, counter, monkeypatch, kind):
    project, sources = project_with_images(tmp_path, counter, count=1)
    source, = sources
    sidecar = source.with_suffix(".txt")
    if kind == "symlink":
        outside = tmp_path / "private.txt"
        outside.write_text("**Description**\nPrivate\n**Tags**\nPrivate")
        sidecar.symlink_to(outside)
    elif kind == "directory":
        sidecar.mkdir()
    elif kind == "fifo":
        os.mkfifo(sidecar)
    else:
        sidecar.write_text("**Description**\nA\n**Tags**\nB")
        real_open = os.open
        def deny_sidecar(path, flags, *args, **kwargs):
            if path == sidecar:
                raise PermissionError("unreadable sidecar")
            return real_open(path, flags, *args, **kwargs)
        monkeypatch.setattr(os, "open", deny_sidecar)
    imported, = project.import_images([source])
    assert project.caption_document(imported.id).description == ""
    assert project.caption_document(imported.id).tags == ""
    assert project.image_path(imported.id).is_file()


def test_body_edits_preserve_overflow_and_other_section_but_reject_model_markers(tmp_path, counter):
    project, _ = project_with_images(tmp_path, counter, "both", count=1)
    project.save_generated_bodies(1, {"description": "A square.", "tags": "Blue, Square"})
    project.save_caption_body(1, "description", "word " * 76)
    assert DatasetProject.open(project.root).caption_body(1, "description").split() == ["word"] * 76
    before = snapshot(project)
    with pytest.raises(ValueError, match="maximum 77"):
        project.finalize_in_project(counter)
    assert snapshot(project) == before
    with pytest.raises(ValueError, match="BOS/EOS"):
        project.save_caption_body(1, "tags", "<|endoftext|>")
    assert snapshot(project) == before
    project.save_caption_body(1, "description", "A different description.")
    assert project.caption_body(1, "tags") == "Blue, Square"


def test_generated_pair_is_atomic_when_one_body_invalid(tmp_path, counter):
    project, _ = project_with_images(tmp_path, counter, "both", count=1)
    project.save_generated_bodies(1, {"description": "Old description", "tags": "Old tags"})
    before = snapshot(project)
    with pytest.raises(ValueError, match="BOS/EOS"):
        project.save_generated_bodies(1, {"description": "New description", "tags": "<|startoftext|>bad"})
    assert snapshot(project) == before


def test_manual_subset_edit_acknowledges_only_its_own_warning(tmp_path, counter):
    project, _ = project_with_images(tmp_path, counter, "both", count=1)
    project.save_generated_bodies(1, {"description": "Partial description", "tags": "Partial tags"},
        "Description: Generation stopped; Tags: Context full; Review whole caption")
    project.save_caption_body(1, "tags", "Corrected tags")
    assert project.entries[0].caption_incomplete_reason == "Description: Generation stopped; Review whole caption"
    # The normal two-field autosave must recognize that only Description changed.
    document = project.caption_document(1).with_body("description", "Corrected description")
    project.save_caption(1, document.serialize(project.caption_policy))
    assert project.entries[0].caption_incomplete_reason == "Review whole caption"
    project.save_caption(1, project.caption_text(1))
    assert project.entries[0].caption_incomplete_reason == "Review whole caption"
    # A single manual review changing both fields acknowledges an unassigned flag.
    document = document.with_body("description", "Reviewed description").with_body("tags", "Reviewed tags")
    project.save_caption(1, document.serialize(project.caption_policy))
    assert not DatasetProject.open(project.root).entries[0].caption_incomplete_reason


@pytest.mark.parametrize("operation", ["replace", "empty", "clear", "prepend", "append"])
def test_bulk_subset_preserves_untouched_and_unassigned_warnings(tmp_path, counter, operation):
    project, _ = project_with_images(tmp_path, counter, "both", count=1)
    warning = "Description: Generation stopped; Tags: Context full; Review whole caption"
    project.save_generated_bodies(1, {"description": "Partial description",
        "tags": "" if operation == "empty" else "Partial tags"}, warning)
    if operation == "clear":
        project.clear_captions([1], target="tags")
    else:
        project.apply_bulk_caption("New tags", target="tags", only_empty=operation == "empty",
            prepend=operation == "prepend", append=operation == "append")
    expected = warning if operation in {"prepend", "append"} else (
        "Description: Generation stopped; Review whole caption")
    assert project.entries[0].caption_incomplete_reason == expected
    assert project.caption_body(1, "description") == "Partial description"
    # Explicit replacement of both acknowledges both section and global warnings.
    project.apply_bulk_caption("Reviewed caption", target="both")
    assert not project.entries[0].caption_incomplete_reason


@pytest.mark.parametrize("api", ["bodies", "target"])
def test_targeted_generation_cannot_clear_an_unrelated_warning(tmp_path, counter, api):
    project, _ = project_with_images(tmp_path, counter, "both", count=1)
    project.save_generated_bodies(1, {"description": "Partial description", "tags": "Partial tags"},
        "Description: Generation stopped; Tags: Context full")
    if api == "bodies":
        project.save_generated_bodies(1, {"tags": "Corrected tags"})
    else:
        project.save_generated_caption(1, "Corrected tags", target="tags")
    assert project.entries[0].caption_incomplete_reason == "Description: Generation stopped"
    with pytest.raises(ValueError, match="incomplete"):
        project.finalize(tmp_path / "export", counter)
    project.save_generated_bodies(1, {"description": "Complete description"})
    assert not project.entries[0].caption_incomplete_reason


def test_generated_warning_merge_and_failed_write_preserve_old_review_status(tmp_path, counter, monkeypatch):
    project, _ = project_with_images(tmp_path, counter, "both", count=1)
    project.save_generated_bodies(1, {"description": "Partial description", "tags": "Partial tags"},
        "Description: Generation stopped; Tags: Context full")
    before = project.caption_text(1)
    atomic_text = dataset._atomic_text

    def fail_caption(path, text):
        if path == project.image_dir / "Img-1.txt":
            raise OSError("interrupted caption commit")
        return atomic_text(path, text)

    monkeypatch.setattr(dataset, "_atomic_text", fail_caption)
    with pytest.raises(OSError, match="interrupted caption commit"):
        project.save_generated_bodies(1, {"description": "New partial description"},
            "Description: New generation stopped")
    assert project.caption_text(1) == before
    assert "Description: Generation stopped" in project.entries[0].caption_incomplete_reason
    assert "Tags: Context full" in project.entries[0].caption_incomplete_reason
    monkeypatch.setattr(dataset, "_atomic_text", atomic_text)
    project.save_generated_bodies(1, {"description": "New partial description"},
        "Description: New generation stopped")
    assert project.entries[0].caption_incomplete_reason == "Tags: Context full; Description: New generation stopped"


def test_empty_generated_update_preserves_warnings(tmp_path, counter):
    project, _ = project_with_images(tmp_path, counter, "both", count=1)
    warning = "Description: Generation stopped; Tags: Context full; Review whole caption"
    project.save_generated_bodies(1, {"description": "Partial description", "tags": "Partial tags"}, warning)
    project.save_generated_bodies(1, {})
    assert project.entries[0].caption_incomplete_reason == warning


def test_generated_text_retains_all_words_and_rejects_markers_beyond_limit(tmp_path, counter):
    project, _ = project_with_images(tmp_path, counter, count=1)
    project.save_generated_caption(1, "word " * 100, target="description")
    assert project.caption_body(1, "description").split() == ["word"] * 100
    before = snapshot(project)
    with pytest.raises(ValueError, match="BOS/EOS"):
        project.save_generated_caption(1, "word " * 100 + "<|endoftext|>", target="description")
    assert snapshot(project) == before


def test_bulk_target_scope_skips_locked_and_preserves_additions_above_limit(tmp_path, counter):
    project, _ = project_with_images(tmp_path, counter, "both", count=3)
    for entry in project.entries:
        project.save_generated_bodies(entry.id, {"description": f"Description {entry.id}", "tags": ""})
    project.save_caption_body(1, "tags", "Existing")
    project.save_caption_body(2, "tags", "Locked tags")
    project.set_caption_locked(2, True)
    assert project.apply_bulk_caption("Blue", target="tags", only_empty=True) == 1
    assert [project.caption_body(i, "tags") for i in (1, 2, 3)] == ["Existing", "Locked tags", "Blue"]
    assert project.apply_bulk_caption("New", target="description", prepend=True, image_ids=[1, 2]) == 1
    assert project.caption_body(1, "description") == "New, Description 1"
    assert project.caption_body(2, "description") == "Description 2"
    project.save_caption_body(1, "tags", "word " * 75)
    assert project.apply_bulk_caption("Additional words", target="tags", append=True, image_ids=[1]) == 1
    assert project.caption_body(1, "tags") == ("word " * 75).strip() + ", Additional words"
    assert project.clear_captions([1, 2], target="description") == 1
    assert project.caption_body(1, "description") == ""
    assert project.caption_body(1, "tags").strip()


def test_finalization_optional_section_counts_and_combined_bucket_metadata(tmp_path, counter):
    project, _ = project_with_images(tmp_path, counter, "description")
    for entry in project.entries:
        project.save_caption_body(entry.id, "description", f"Description {entry.id}")
    with pytest.raises(ValueError, match="Img-1.txt.*Tags section is empty"):
        project.finalize_buckets_in_project(counter)
    for entry in project.entries:
        project.save_caption_body(entry.id, "tags", "Blue")
    buckets = project.finalize_buckets_in_project(counter)
    assert len(buckets) == 2
    manifest, _ = load_training_dataset(buckets[0].parent)
    assert manifest["caption_format"] == "structured"
    assert manifest["caption_policy_version"] == POLICY_VERSION
    for entry in manifest["entries"]:
        assert entry["caption_sections"]["tags"]["tokens"]["clip_l"] == 3
        assert entry["caption_sections"]["tags"]["sha256"] == hashlib.sha256(b"Blue").hexdigest()
    assert manifest["finalized_caption_policy"] == "both"


def test_sealed_verifier_rejects_bad_section_hash_or_legacy_policy(tmp_path, counter):
    project, _ = project_with_images(tmp_path, counter, "both", count=1)
    project.save_generated_bodies(1, {"description": "A square.", "tags": "Square"})
    exported = project.finalize(tmp_path / "export", counter)
    metadata = exported / "manifest.json"
    manifest = json.loads(metadata.read_text())
    manifest["entries"][0]["caption_sections"]["tags"]["sha256"] = "bad"
    metadata.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="tags.*integrity"):
        verify_finalized(exported)
    manifest.pop("caption_policy_version")
    metadata.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsupported caption policy"):
        verify_finalized(exported)


def test_recrop_preserves_draft_text_even_when_source_sidecar_changes(tmp_path, counter):
    project, sources = project_with_images(tmp_path, counter, "both", count=1)
    source = sources[0]
    text = "**Description**\n" + "word " * 100 + "\n\n**Tags**\nBlue, Square"
    source.with_suffix(".txt").write_text(text)
    project.save_generated_bodies(1, {"description": "Keep this draft.", "tags": "Existing tags"})
    original_txt = (project.image_dir / "Img-1.txt").read_bytes()
    approved_source, = project.scan_crop_sources([source])
    project.recrop_image(1, ApprovedCrop(approved_source, (0, 0, *approved_source.size)))
    assert counter.count(project.caption_body(1, "description")).valid
    assert (project.image_dir / "Img-1.txt").read_bytes() == original_txt
    assert source.with_suffix(".txt").read_text() == text
