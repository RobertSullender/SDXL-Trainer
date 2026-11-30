"""Strict caption files preserve bodies while selecting native CLIP inputs."""
import pytest

from sdxl_trainer.caption_policy import (
    CaptionDocument, LABELS, caption_format, parse_caption, prepare_import_caption,
    required_sections, selected_bodies, validate_caption,
)
from sdxl_trainer.tokens import TokenCounter, TokenCounts


class Words:
    model_max_length = 77

    def __init__(self, multiplier=1):
        self.multiplier = multiplier

    def __call__(self, text, **kwargs):
        return {"input_ids": [0] + [2] * (len(text.split()) * self.multiplier) + [1]}


@pytest.fixture
def counter():
    return TokenCounter(Words(), Words())


@pytest.mark.parametrize("policy", LABELS)
def test_document_round_trip_keeps_only_explicit_caption_bodies(policy):
    document = CaptionDocument(standard="A blue shirt.", description="A blue shirt.", tags="Blue Shirt, Studio")
    text = document.serialize(policy)
    parsed = parse_caption(text, policy)
    if policy == "standard":
        assert parsed.standard == "A blue shirt." and parsed.tags == ""
    else:
        assert parsed.description == "A blue shirt."
        assert parsed.tags == "Blue Shirt, Studio"
        assert text == "**Description**\nA blue shirt.\n\n**Tags**\nBlue Shirt, Studio"


def test_headers_tolerate_case_order_bom_crlf_and_supported_decoration():
    text = "\ufeff tags: \r\nBlue Shirt\r\n\r\n **DESCRIPTION:** \r\nA blue shirt.\r\n"
    doc = parse_caption(text, "alternate")
    assert doc == CaptionDocument(description="A blue shirt.", tags="Blue Shirt")
    assert doc.serialize("alternate").startswith("**Description**")


@pytest.mark.parametrize("text, reason", [
    ("**Description**\nA\n**Description**\nB", "more than once"),
    ("Outside\n**Description**\nA\n**Tags**\nB", "before its first"),
    ("**Description** text\nA\n**Tags**\nB", "Malformed"),
    ("**Description**\nA\n**Notes**\nB", "Unsupported"),
    ("A plain caption", "headings are missing"),
    ("**Description**\nA\0\n**Tags**\nB", "NUL"),
])
def test_malformed_structured_captions_do_not_fall_back(text, reason):
    with pytest.raises(ValueError, match=reason):
        parse_caption(text, "alternate")


@pytest.mark.parametrize("marker", ["<|startoftext|>", "<|endoftext|>", "<|ENDOfTEXT|>"])
def test_literal_model_markers_rejected_everywhere(counter, marker):
    with pytest.raises(ValueError, match="BOS/EOS"):
        parse_caption(marker, "standard")
    with pytest.raises(ValueError, match="BOS/EOS"):
        CaptionDocument().with_body("tags", marker)
    with pytest.raises(ValueError, match="BOS/EOS"):
        validate_caption(CaptionDocument(standard=marker), "standard", counter)


def test_headers_are_not_caption_field_text(counter):
    with pytest.raises(ValueError, match="application adds"):
        validate_caption(CaptionDocument(description="**Description**\nA"), "description", counter)


def test_legacy_standard_document_rejects_section_headings():
    with pytest.raises(ValueError, match="Section headings"):
        parse_caption("**Description**\nA\n**Tags**\nB", "standard")


@pytest.mark.parametrize(("policy", "required"), [
    ("standard", ("standard",)), ("description", ("description",)),
    ("tags", ("tags",)), ("alternate", ("description", "tags")),
    ("both", ("description", "tags")),
])
def test_each_mode_requires_only_its_selected_bodies(policy, required, counter):
    assert required_sections(policy) == required
    doc = CaptionDocument(**{section: "A" for section in required})
    if policy in ("description", "tags"):
        with pytest.raises(ValueError, match="section is empty"):
            validate_caption(doc, policy, counter)
    counts = validate_caption(doc, policy, counter, require_complete=False)
    assert all(counts[name] == TokenCounts(3, 3) for name in required)


def test_empty_drafts_allowed_but_selected_empty_body_cannot_train(counter):
    doc = parse_caption("", "both")
    assert doc == CaptionDocument()
    validate_caption(doc, "both", counter, require_complete=False)
    with pytest.raises(ValueError, match="Description section is empty"):
        validate_caption(doc, "both", counter)
    with pytest.raises(ValueError, match="empty"):
        selected_bodies(doc, "both")


@pytest.mark.parametrize(("words", "valid"), [(74, True), (75, True), (76, False)])
def test_body_boundaries_include_bos_eos(counter, words, valid):
    doc = CaptionDocument(description=" ".join(["word"] * words), tags="A")
    if valid:
        assert validate_caption(doc, "both", counter)["description"].clip_l == words + 2
    else:
        with pytest.raises(ValueError, match="Description: CLIP-L 78, CLIP-G 78"):
            validate_caption(doc, "both", counter)


def test_unused_populated_body_must_also_fit_and_both_encoders_matter():
    counter = TokenCounter(Words(), Words(2))
    doc = CaptionDocument(description="A", tags=" ".join(["word"] * 38))
    with pytest.raises(ValueError, match="Tags: CLIP-L 40, CLIP-G 78"):
        validate_caption(doc, "description", counter)


def test_visit_alternation_is_per_image_epoch_and_both_is_ordered():
    doc = CaptionDocument(standard="S", description="D", tags="T")
    assert [selected_bodies(doc, "alternate", epoch)[0] for epoch in range(4)] == ["D", "T", "D", "T"]
    assert selected_bodies(doc, "both") == ("D", "T")
    assert selected_bodies(doc, "description") == ("D",)
    assert selected_bodies(doc, "tags") == ("T",)
    assert selected_bodies(doc, "standard") == ("S",)
    with pytest.raises(ValueError, match="nonnegative"):
        selected_bodies(doc, "alternate", -1)


@pytest.mark.parametrize("text", [
    "A plain caption", "Description: A\nTags: B", "**Tags**\nBlue", "**Description**\nA",
    "**Description**\nA\n**Tags**\nT\n**Tags**\nX", "Description:\nA\nTags:\nB",
    "Model: Person\nUrl: test", "**Description**\nA\n**Tags**\nT\0",
])
def test_import_skips_unsupported_pairs(text, counter):
    assert parse_caption(prepare_import_caption(text, counter), "both") == CaptionDocument()


def test_import_preserves_full_length_of_each_section(counter):
    source = "\ufeff**Description**\r\n" + "Word " * 95 + "\r\n\r\n**Tags**\r\n" + "Blue " * 110
    doc = parse_caption(prepare_import_caption(source, counter), "both")
    assert doc.description.split() == ["Word"] * 95
    assert doc.tags.split() == ["Blue"] * 110


def test_import_without_exact_tokenizers_still_allows_image():
    for text in ("", "**Description**\nA\n**Tags**\nT"):
        assert parse_caption(prepare_import_caption(text, None), "both") == CaptionDocument()


def test_unknown_policy_and_section_rejected():
    with pytest.raises(ValueError, match="Unknown caption policy"):
        caption_format("chunked")
    with pytest.raises(ValueError, match="Unknown caption section"):
        CaptionDocument().body("notes")
