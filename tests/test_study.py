"""Study Dataset uses draft entries, while reporting visual and textual variety separately."""
from collections import Counter
from concurrent.futures import CancelledError
import os
from threading import Thread

from PIL import Image
import pytest

from sdxl_trainer.caption_policy import CaptionDocument
from sdxl_trainer.dataset import DatasetProject
from sdxl_trainer.study import build_study
from sdxl_trainer.tokens import TokenCounter
from sdxl_trainer.training.worker import bucket_batches
from test_tokens import Tokenizer


@pytest.fixture
def draft(tmp_path):
    captions = [
        ("Warm  Lighting, warm lighting.", "Warm Lighting, warm lighting; portrait"),
        ("Warm lighting, warm lighting.", "WARM LIGHTING, warm lighting; portrait"),
        ("Portrait in Warm LIGHTING.", "portrait"),
        ("Facing left.", "Profile"),
        ("Look at WARM LIGHTING.", "Warm Lighting，teal"),
        ("Look at artificial warmth.", "cool teal"),
        ("Wide view.", ""),
        ("Sidelit seat.", "Warm lighting setup"),
    ]
    originals = tmp_path / "originals"
    originals.mkdir()
    for number in range(1, 9):
        size = (144, 144) if number <= 4 or number == 8 else (168, 96)
        color = "red" if number <= 4 else "blue" if number < 8 else "green"
        Image.new("RGB", size, color).save(originals / f"source-{number}.png")
    project = DatasetProject.create(tmp_path / "draft")
    project.import_images([originals], allow_upscale=True)
    for number, (desc, tags) in enumerate(captions, 1):
        project.save_caption(number, CaptionDocument(description=desc, tags=tags).serialize("both"))
    project.caption_counter = TokenCounter(Tokenizer(), Tokenizer())
    project.set_caption_locked(1, True)
    return project


def test_occupied_buckets_and_partial_batches_match_trainer(draft):
    report = build_study(draft, 4)
    assert len(report.rows) == 8 and report.distinct_count == 3
    assert [(b.size, b.entries, b.percent, b.distinct, b.batches) for b in report.buckets] == [
        ((1024, 1024), 5, 62.5, 2, 2), ((1344, 768), 3, 37.5, 1, 1)]
    entries = [dict(width=row.size[0], height=row.size[1]) for row in report.rows]
    actual = bucket_batches(entries, 4, 71, 0)
    assert Counter(report.rows[batch[0]].size for batch in actual) == {
        b.size: b.batches for b in report.buckets}
    assert sorted(i for indices in actual for i in indices) == list(range(len(entries)))


def test_frequency_matches_original_spans_and_union_of_presentations(draft):
    report = build_study(draft, 4)
    phrase = " wARm\tLighting "
    both, = report.frequencies("both", phrase)
    assert (both.description, both.tags, both.entries, both.percent, both.distinct) == (6, 5, 4, 50, 2)
    hits = report.matches("both", phrase)
    assert [m.row.id for m in hits] == [1, 2, 3, 5]
    first = hits[0]
    assert first.row.locked
    assert [first.row.description[s:e] for s, e in first.description_spans] == ["Warm  Lighting", "warm lighting"]
    assert [first.row.tags[s:e] for s, e in first.tag_spans] == ["Warm Lighting", "warm lighting"]
    assert report.frequencies("tags", "warm") == []
    assert report.frequencies("description", "light") == []
    assert report.frequencies("both", "Description") == []
    tags = report.frequencies("tags")
    assert tags[0].text == "Warm Lighting" and tags[0].tags == 5
    assert not any(t.description for t in tags)
    phrase_row = next(t for t in report.frequencies("description") if " ".join(t.text.lower().split()) == "warm lighting")
    assert (phrase_row.description, phrase_row.tags, phrase_row.entries) == (6, 0, 4)
    assert all(len(t.text.split()) in (2, 3) for t in report.frequencies("description"))
    scoped, = report.frequencies("tags", phrase, (1344, 768))
    assert (scoped.tags, scoped.entries, scoped.percent, scoped.distinct) == (1, 1, pytest.approx(100 / 3), 1)
    assert report.frequencies("both", "very long unknown phrase") == []


def test_exact_copy_variants_and_project_files_remain_unchanged(draft):
    def files():
        return {p.relative_to(draft.root): (p.stat().st_mtime_ns, p.read_bytes())
                for p in draft.root.rglob("*") if p.is_file()}

    before = files()
    report = build_study(draft, 1)
    a, b, c = report.copy_groups("both")
    assert [len(g.rows) for g in (a, b, c)] == [4, 3, 1]
    assert (a.descriptions, a.tag_lists, a.variants) == (3, 3, 3)
    assert (b.descriptions, b.tag_lists, b.variants) == (3, 2, 2)
    assert report.copy_groups("description")[1].variants == 3
    assert report.copy_groups("tags")[1].variants == 2
    assert report.copy_groups("alternate")[1].variants == 2
    assert report.copy_groups("both", (1344, 768)) == (b,)
    assert [(row.id, message) for row, message in report.issues("description")] == [
        (7, "Missing Tags (required to finalize)")]
    assert report.issues("alternate")[0][1] == "Missing Tags"
    changed = CaptionDocument(description=report.rows[1].description, tags="Low angle")
    preview = build_study(draft, 1, overrides={2: changed})
    assert preview.copy_groups("both")[0].variants == 4
    assert preview.copy_groups("alternate")[0].variants == 3
    assert files() == before


def test_current_editor_overlay_cancellation_and_legacy_caption(draft):
    original = draft.caption_text(8)
    draft.legacy_plain_captions = True
    (draft.image_dir / "Img-7.txt").write_text("An older plain caption.")
    current = CaptionDocument(description="👒 Very very very red. Under bright sunlight. Under  bright SUNLIGHT.",
                              tags="Straße; red")
    report = build_study(draft, 4, overrides={8: current})
    assert draft.caption_text(8) == original
    assert report.rows[6].description == "An older plain caption."
    item, = report.matches("description", "very very")
    assert item.description_spans == ((2, 11), (7, 16))
    assert report.frequencies("description", "very very")[0].description == 2
    recurring = {item.text.casefold(): item for item in report.frequencies("description")}
    assert recurring["under bright sunlight"].description == 2
    assert recurring["under bright sunlight"].entries == 1
    assert report.frequencies("tags", "STRASSE")[0].text == "Straße"

    def cancel():
        return True

    for operation in (lambda: build_study(draft, 4, cancelled=cancel),
                      lambda: report.frequencies("both", cancelled=cancel),
                      lambda: report.matches("description", "portrait", cancelled=cancel),
                      lambda: report.copy_groups("tags", cancelled=cancel),
                      lambda: report.issues("alternate", cancelled=cancel)):
        with pytest.raises(CancelledError):
            operation()


def test_unreadable_and_nonregular_caption_still_contribute_to_buckets(draft, tmp_path):
    (draft.image_dir / "Img-2.txt").unlink()
    (draft.image_dir / "Img-3.txt").write_bytes(b"\xff\xfe")
    external = tmp_path / "external.txt"
    external.write_text("external caption")
    symlink = draft.image_dir / "Img-4.txt"
    symlink.unlink()
    symlink.symlink_to(external)
    # Supply EOF if a future regression opens the FIFO in blocking mode.
    fifo = draft.image_dir / "Img-5.txt"
    fifo.unlink()
    os.mkfifo(fifo)
    writer = Thread(target=lambda: os.close(os.open(fifo, os.O_WRONLY)), daemon=True)
    writer.start()
    try:
        report = build_study(draft, 2)
    finally:
        reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
        try:
            writer.join(timeout=2)
        finally:
            os.close(reader)
    assert len(report.rows) == 8
    assert [r.id for r in report.rows if r.error] == [2, 3, 4, 5]
    assert [row.id for row, _ in report.issues("both")] == [2, 3, 4, 5, 7]
    assert report.buckets[0].entries == 5
