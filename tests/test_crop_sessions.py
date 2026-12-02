from copy import deepcopy
import json
from pathlib import Path

from caption_samples import paired
from PIL import Image
import pytest

from sdxl_trainer import crop_sessions
from sdxl_trainer import dataset
from sdxl_trainer.dataset import ApprovedCrop, DatasetProject, sha256, verify_finalized
from sdxl_trainer.project_remove import remove_images
from sdxl_trainer.tokens import TokenCounter


def project_with_sources(tmp_path, count=3, size=(1600, 1100)):
    originals = tmp_path / "originals"
    originals.mkdir()
    for index in range(count):
        image = Image.new("RGB", size, (index * 40, 50, 100))
        image.save(originals / f"Source-{index}.png")
        (originals / f"Source-{index}.txt").write_text(paired(f"Source caption {index}"), encoding="utf-8")
    project = DatasetProject.create(tmp_path / "draft")
    class Tokenizer:
        model_max_length = 77
        def __call__(self, text, **kwargs):
            return {"input_ids": [0, *range(len(text.split())), 1]}
    project.caption_counter = TokenCounter(Tokenizer(), Tokenizer())
    sources = project.scan_crop_sources([originals])
    return project, sources, {path: path.read_bytes() for path in originals.iterdir()}


def test_saved_review_round_trip_and_partial_import_keeps_pending_sources(tmp_path):
    project, sources, before = project_with_sources(tmp_path)
    state = crop_sessions.create_session(project, sources, "crop", "#ffffff", True)
    state["rows"][0].update(box=[100, 30, 1500, 1050], bucket=[1024, 1024], status="Approved")
    state["rows"][2]["status"] = "Skipped"
    state["backdrop"] = 173
    state["current"] = state["rows"][1]["id"]
    crop_sessions.save_session(project, state)
    assert crop_sessions.load_session(project) == state
    imported, remaining = crop_sessions.import_approved(project, state)
    assert len(imported) == 1
    assert imported[0].crop_review_id == state["rows"][0]["id"]
    assert imported[0].source_crop_box == [100, 30, 1500, 1050]
    assert imported[0].source_identity == list(sources[0].identity)
    assert project.caption_body(1) == "Source caption 0"
    assert [row["status"] for row in remaining["rows"]] == ["Imported", "Pending", "Skipped"]
    assert crop_sessions.has_remaining(remaining)
    assert all(path.read_bytes() == data for path, data in before.items())
    reopened = DatasetProject.open(project.root)
    assert crop_sessions.load_session(reopened) == remaining
    again, unchanged = crop_sessions.import_approved(reopened, remaining)
    assert again == [] and len(reopened.entries) == 1 and unchanged == remaining


def test_partial_import_can_target_approved_subset_and_removes_no_unselected_entries(tmp_path):
    project, sources, _ = project_with_sources(tmp_path)
    state = crop_sessions.create_session(project, sources, "crop", "#000000", True)
    for row in state["rows"]:
        row["status"] = "Approved"
    imported, state = crop_sessions.import_approved(project, state, [state["rows"][1]["id"]])
    assert [entry.source for entry in imported] == [str(sources[1].path)]
    assert [row["status"] for row in state["rows"]] == ["Approved", "Imported", "Approved"]
    imported, state = crop_sessions.import_approved(project, state)
    assert [entry.id for entry in imported] == [2, 3]
    assert not crop_sessions.has_remaining(state)


def test_progress_save_failure_after_project_commit_recovers_without_duplicate_imports(tmp_path, monkeypatch):
    project, sources, _ = project_with_sources(tmp_path, 1)
    state = crop_sessions.create_session(project, sources, "crop", "#000000", True)
    state["rows"][0]["status"] = "Approved"
    crop_sessions.save_session(project, state)
    with monkeypatch.context() as changes:
        changes.setattr(crop_sessions, "save_session", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            crop_sessions.import_approved(project, state)
    assert len(project.entries) == 1
    reopened = DatasetProject.open(project.root)
    restored = crop_sessions.load_session(reopened)
    assert restored["rows"][0]["status"] == "Imported"
    entries, _ = crop_sessions.import_approved(reopened, restored)
    assert entries == [] and len(reopened.entries) == 1


def test_source_change_stops_entire_approved_import_and_keeps_saved_choices(tmp_path):
    project, sources, _ = project_with_sources(tmp_path, 2)
    state = crop_sessions.create_session(project, sources, "crop", "#000000", True)
    for row in state["rows"]:
        row["status"] = "Approved"
    crop_sessions.save_session(project, state)
    Image.new("RGB", (1600, 1100), "purple").save(sources[1].path)
    restored = crop_sessions.load_session(project)
    assert restored == state
    with pytest.raises(ValueError, match="Source changed"):
        crop_sessions.import_approved(project, restored)
    assert project.entries == [] and not list(project.image_dir.iterdir())
    assert crop_sessions.load_session(project) == state


def test_active_session_is_preserved_but_finished_session_can_be_replaced(tmp_path):
    project, sources, _ = project_with_sources(tmp_path, 1)
    state = crop_sessions.create_session(project, sources, "crop", "#000000", True)
    with pytest.raises(ValueError, match="Resume"):
        crop_sessions.create_session(project, sources, "pad", "#ffffff", True)
    with pytest.raises(ValueError, match="still has"):
        crop_sessions.clear_completed_session(project)
    state["rows"][0]["status"] = "Skipped"
    crop_sessions.save_session(project, state)
    new_state = crop_sessions.create_session(project, sources, "pad", "#ffffff", True)
    assert new_state["session_id"] != state["session_id"]
    assert new_state["rows"][0]["status"] == "Pending"


@pytest.mark.parametrize("operation", ["load", "save", "create", "exists"])
def test_session_symlinks_never_change_the_target(tmp_path, operation):
    project, sources, _ = project_with_sources(tmp_path, 1)
    state = crop_sessions.create_session(project, sources, "crop", "#000000", True)
    path = project.root / crop_sessions.FILENAME
    path.unlink()
    outside = tmp_path / "outside.json"
    outside.write_text("original")
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="regular file"):
        if operation == "load": crop_sessions.load_session(project)
        elif operation == "save": crop_sessions.save_session(project, state)
        elif operation == "create": crop_sessions.create_session(project, sources, "crop", "#000000", True)
        else: crop_sessions.session_exists(project)
    assert outside.read_text() == "original"


@pytest.mark.parametrize("mutate", [
    lambda state: state["rows"][0].update(box=[0, 0, 99999, 10]),
    lambda state: state["rows"][0].update(bucket=[1000, 1000]),
    lambda state: state.update(backdrop=256),
    lambda state: state["rows"].append(deepcopy(state["rows"][0])),
    lambda state: state.update(current="not-a-row"),
])
def test_invalid_crop_state_does_not_replace_the_previous_save(tmp_path, mutate):
    project, sources, _ = project_with_sources(tmp_path, 1)
    state = crop_sessions.create_session(project, sources, "crop", "#000000", True)
    before = (project.root / crop_sessions.FILENAME).read_bytes()
    mutate(state)
    with pytest.raises(ValueError):
        crop_sessions.save_session(project, state)
    assert (project.root / crop_sessions.FILENAME).read_bytes() == before


def test_approved_upscale_is_rejected_when_disabled(tmp_path):
    project, sources, _ = project_with_sources(tmp_path, 1, (100, 100))
    state = crop_sessions.create_session(project, sources, "crop", "#000000", False)
    state["rows"][0]["status"] = "Approved"
    with pytest.raises(ValueError, match="requires upscaling"):
        crop_sessions.import_approved(project, state)
    assert not project.entries


def test_recrop_preserves_current_caption_and_changes_only_target_draft(tmp_path):
    project, sources, before = project_with_sources(tmp_path, 2)
    project.import_images([source.path for source in sources])
    project.save_caption(1, paired("Caption to replace"))
    project.save_caption(2, paired("Keep second caption"))
    class Tokenizer:
        model_max_length = 77
        def __call__(self, text, **kwargs): return {"input_ids": [0, 1, 2]}
    output = project.finalize(tmp_path / "export", TokenCounter(Tokenizer(), Tokenizer()))
    sealed = {path.relative_to(output): path.read_bytes() for path in output.rglob("*") if path.is_file()}
    second_before = project.image_path(2).read_bytes()
    changed = project.recrop_image(1, ApprovedCrop(sources[0], (0, 0, 1000, 1000), (1024, 1024)))
    assert changed and project.caption_body(1) == "Caption to replace" and project.entries[0].caption_incomplete_reason == ""
    assert (project.image_dir / "Img-1.txt").read_text() == paired("Caption to replace")
    assert (project.entries[0].width, project.entries[0].height) == (1024, 1024)
    assert project.entries[0].source_crop_box == [0, 0, 1000, 1000]
    assert project.image_path(2).read_bytes() == second_before and project.caption_body(2) == "Keep second caption"
    assert all((output / path).read_bytes() == data for path, data in sealed.items())
    verify_finalized(output)
    assert all(path.read_bytes() == data for path, data in before.items())
    assert DatasetProject.open(project.root).entries == project.entries


@pytest.mark.parametrize("changed", [False, True], ids=["identical-pixels", "changed-pixels"])
def test_recrop_keeps_caption_with_or_without_pixel_change(tmp_path, changed):
    project, sources, _ = project_with_sources(tmp_path, 1)
    project.import_approved_crops([ApprovedCrop(sources[0], (0, 0, *sources[0].size))])
    project.save_generated_caption(1, paired("Partial caption"), "Need review")
    sources[0].path.with_suffix(".txt").unlink()
    crop = (ApprovedCrop(sources[0], (0, 0, 1000, 1000), (1024, 1024)) if changed else
            ApprovedCrop(sources[0], (0, 0, *sources[0].size)))
    assert project.recrop_image(1, crop) is changed
    assert project.caption_body(1) == "Partial caption"
    assert project.entries[0].caption_incomplete_reason == "Need review"


@pytest.mark.parametrize(("raw", "expected"), [
    (b"Updated source tags\nMore source details", "Updated source tags\nMore source details"),
    (b"", ""),
    (b"\xef\xbb\xbfUnicode source: caf\xc3\xa9", "Unicode source: caf\u00e9"),
], ids=["text", "empty-caption", "utf8-bom"])
def test_identical_recrop_keeps_edited_text_and_incomplete_status(tmp_path, raw, expected):
    project, sources, _ = project_with_sources(tmp_path, 1)
    project.import_approved_crops([ApprovedCrop(sources[0], (0, 0, *sources[0].size))])
    project.save_generated_caption(1, paired("Old partial generated caption"), "Need review")
    sidecar = sources[0].path.with_suffix(".txt")
    sidecar.write_bytes(raw)
    image_before = project.image_path(1).read_bytes()
    original_before = sources[0].path.read_bytes()
    assert project.recrop_image(1, ApprovedCrop(sources[0], (0, 0, *sources[0].size))) is False
    assert project.image_path(1).read_bytes() == image_before
    assert project.caption_body(1) == "Old partial generated caption"
    assert project.entries[0].caption_incomplete_reason == "Need review"
    assert sources[0].path.read_bytes() == original_before and sidecar.read_bytes() == raw


def test_recrop_preserves_renumbered_draft_caption(tmp_path):
    project, sources, _ = project_with_sources(tmp_path, 2)
    project.import_images([source.path for source in sources])
    remove_images(project, [1])
    assert project.entries[0].image == "Img-1.png" and project.entries[0].source == str(sources[1].path)
    original_sidecar = sources[1].path.with_suffix(".txt")
    original_sidecar.write_text("Fresh tags from Source-1.txt", encoding="utf-8")
    project.save_caption(1, paired("Different draft caption"))
    project.recrop_image(1, ApprovedCrop(sources[1], (0, 0, 1000, 1000), (1024, 1024)))
    assert project.caption_body(1) == "Different draft caption"
    assert not (project.image_dir / "Source-1.txt").exists()
    assert not (project.image_dir / "Img-2.txt").exists()


@pytest.mark.parametrize("invalid", ["utf8", "nul", "symlink", "directory"])
def test_invalid_recrop_source_caption_preserves_all_existing_draft_files(tmp_path, invalid):
    project, sources, _ = project_with_sources(tmp_path, 1)
    project.import_images([sources[0].path])
    project.save_generated_caption(1, paired("Keep edited draft caption"), "Prior incomplete status")
    sidecar = sources[0].path.with_suffix(".txt")
    outside = tmp_path / "outside-caption.txt"
    outside.write_text("Outside text must remain intact", encoding="utf-8")
    if invalid == "utf8":
        sidecar.write_bytes(b"Invalid \xff caption")
    elif invalid == "nul":
        sidecar.write_bytes(b"Invalid \0 caption")
    else:
        sidecar.unlink()
        if invalid == "symlink": sidecar.symlink_to(outside)
        else: sidecar.mkdir()
    original_before = sources[0].path.read_bytes()
    caption_before = (project.image_dir / "Img-1.txt").read_bytes()
    assert project.recrop_image(1, ApprovedCrop(sources[0], (0, 0, 1000, 1000), (1024, 1024)))
    assert project.entries[0].caption_incomplete_reason == "Prior incomplete status"
    assert (project.image_dir / "Img-1.txt").read_bytes() == caption_before
    assert sources[0].path.read_bytes() == original_before
    assert outside.read_text() == "Outside text must remain intact"
    assert not list(project.root.glob(".recrop-*"))


def test_recrop_failure_restores_png_caption_manifest_and_memory(tmp_path, monkeypatch):
    project, sources, _ = project_with_sources(tmp_path, 1)
    project.import_images([sources[0].path]); project.save_caption(1, paired("Keep caption"))
    before = {path: path.read_bytes() for path in (project.image_path(1), project.image_dir / "Img-1.txt", project.root / "project.json")}
    old_entries = list(project.entries)
    writes = []
    atomic_text = dataset._atomic_text
    def record_write(path, text):
        atomic_text(path, text)
        if path == project.image_dir / "Img-1.txt":
            writes.append(text)
    monkeypatch.setattr(dataset, "_atomic_text", record_write)
    monkeypatch.setattr(project, "save", lambda: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        project.recrop_image(1, ApprovedCrop(sources[0], (0, 0, 1000, 1000), (1024, 1024)))
    assert project.entries == old_entries
    assert not writes
    assert all(path.read_bytes() == data for path, data in before.items())
    assert not list(project.root.glob(".recrop-*"))


def test_recrop_changed_original_stops_before_replacing_draft(tmp_path):
    project, sources, _ = project_with_sources(tmp_path, 1)
    project.import_images([sources[0].path]); project.save_caption(1, paired("Keep caption"))
    before = project.image_path(1).read_bytes()
    Image.new("RGB", sources[0].size, "green").save(sources[0].path)
    with pytest.raises(ValueError, match="Source changed"):
        project.recrop_image(1, ApprovedCrop(sources[0], (0, 0, 1000, 1000)))
    assert project.image_path(1).read_bytes() == before and project.caption_body(1) == "Keep caption"


@pytest.mark.parametrize("failure", ["changed-source", "publish-second"])
def test_recrop_batch_failures_keep_all_draft_images_and_captions(tmp_path, monkeypatch, failure):
    project, sources, _ = project_with_sources(tmp_path, 2)
    project.import_images([source.path for source in sources])
    old_entries = deepcopy(project.entries)
    files = [project.root / "project.json", *project.image_dir.iterdir()]
    before = {path: path.read_bytes() for path in files}
    crops = {index: ApprovedCrop(source, (0, 0, 1000, 1000), (1024, 1024))
             for index, source in enumerate(sources, 1)}
    if failure == "changed-source":
        Image.new("RGB", sources[1].size, "green").save(sources[1].path)
        expected_error, expected_message = ValueError, "Source changed"
    else:
        real_replace = dataset.os.replace
        def fail_second(source, target):
            if Path(source).name == "Img-2.png" and Path(target) == project.image_path(2):
                raise OSError("simulated write failure")
            return real_replace(source, target)
        monkeypatch.setattr(dataset.os, "replace", fail_second)
        expected_error, expected_message = OSError, "simulated write failure"
    with pytest.raises(expected_error, match=expected_message):
        project.recrop_images(crops)
    assert project.entries == old_entries and DatasetProject.open(project.root).entries == old_entries
    assert all(path.read_bytes() == data for path, data in before.items())
    assert not list(project.root.glob(".recrop-*"))
