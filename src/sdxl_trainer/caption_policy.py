"""One caption contract for editing, import, verification and training.

Section headings are file structure only. Drafts retain their full text.
Each finalized body must fit one native window on both SDXL tokenizers.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Any, Callable


POLICY_VERSION = "strict-caption-v1"
LABELS = {
    "description": "Description Only",
    "tags": "Tags Only",
    "alternate": "Alternate Description & Tags",
    "both": "Both Description & Tags (Separate Windows)",
}
SECTIONS = ("standard", "description", "tags")
_HEADER = re.compile(
    r"^\s*(?:\*\*\s*(description|tags)\s*:?\s*\*\*\s*:?|"
    r"(description|tags)\s*:?)\s*$", re.IGNORECASE,
)
_BROKEN_HEADER = re.compile(r"^\s*(?:[*#]+\s*)?(description|tags)\s*(?::|\*|$)", re.IGNORECASE)
_BOLD_HEADER = re.compile(r"^\s*\*\*[^*\n]+\*\*\s*:?\s*$")
_SPECIAL = re.compile(r"<\|(?:startoftext|endoftext)\|>", re.IGNORECASE)


def caption_format(policy: str) -> str:
    if policy != "standard" and policy not in LABELS:
        raise ValueError(f"Unknown caption policy: {policy!r}.")
    return "standard" if policy == "standard" else "structured"


def required_sections(policy: str) -> tuple[str, ...]:
    caption_format(policy)
    return {"standard": ("standard",), "description": ("description",),
            "tags": ("tags",), "alternate": ("description", "tags"),
            "both": ("description", "tags")}[policy]


def _check_text(text: str) -> None:
    if not isinstance(text, str):
        raise TypeError("Caption must be text.")
    if "\0" in text:
        raise ValueError("Caption contains a NUL character.")
    if _SPECIAL.search(text):
        raise ValueError("Remove literal BOS/EOS markers; SDXL-Trainer adds them automatically.")


@dataclass(frozen=True)
class CaptionDocument:
    standard: str = ""
    description: str = ""
    tags: str = ""

    def body(self, section: str) -> str:
        if section not in SECTIONS:
            raise ValueError(f"Unknown caption section: {section!r}.")
        return getattr(self, section)

    def with_body(self, section: str, text: str) -> "CaptionDocument":
        self.body(section)
        check_caption_body(text)
        return replace(self, **{section: text})

    def serialize(self, policy: str) -> str:
        if caption_format(policy) == "standard":
            check_caption_body(self.standard)
            return self.standard
        check_caption_body(self.description)
        check_caption_body(self.tags)
        return f"**Description**\n{self.description.strip()}\n\n**Tags**\n{self.tags.strip()}"


def has_section_headers(text: str) -> bool:
    """True for recognized or malformed Description/Tags header lines."""
    return any(_HEADER.fullmatch(line) or _BROKEN_HEADER.match(line) for line in text.splitlines())


def check_caption_body(text: str) -> None:
    _check_text(text)
    if has_section_headers(text) or any(_BOLD_HEADER.fullmatch(line) for line in text.splitlines()):
        raise ValueError("Section headings do not belong inside a caption field; the application adds them automatically.")


def parse_caption(text: str, policy: str) -> CaptionDocument:
    """Parse without guessing section boundaries or removing body content.

    Empty drafts are permitted. The legacy Standard format can be read for
    archive verification. New training datasets use both section headings.
    """
    form = caption_format(policy)
    _check_text(text)
    text = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if form == "standard":
        check_caption_body(text)
        return CaptionDocument(standard=text)
    if not text.strip():
        return CaptionDocument()

    values: dict[str, list[str]] = {}
    active = None
    before = []
    for line in text.split("\n"):
        header = _HEADER.fullmatch(line)
        if header:
            active = next(value for value in header.groups() if value).lower()
            if active in values:
                raise ValueError(f"{active.title()} heading appears more than once.")
            values[active] = []
        elif _BROKEN_HEADER.match(line):
            raise ValueError(f"Malformed section heading: {line.strip()!r}. Put Description or Tags on its own line.")
        elif _BOLD_HEADER.fullmatch(line):
            raise ValueError(f"Unsupported section heading: {line.strip()!r}. Use Description and Tags only.")
        elif active is None:
            before.append(line)
        else:
            values[active].append(line)
    if not values:
        raise ValueError("Description/Tags headings are missing.")
    if set(values) != {"description", "tags"}:
        raise ValueError("Caption must include both Description and Tags headings.")
    if any(line.strip() for line in before):
        raise ValueError("Caption contains text before its first Description/Tags heading.")
    return CaptionDocument(**{name: "\n".join(lines).strip() for name, lines in values.items()})


def validate_caption(document: CaptionDocument, policy: str, counter: Any, *,
                     require_complete: bool = True) -> dict[str, Any]:
    """Validate both caption bodies before sealing or training.

    Empty draft sections have a count of two (BOS/EOS) but are not usable
    training bodies. Counts always exclude file-format headings.
    """
    form = caption_format(policy)
    names = ("standard",) if form == "standard" else ("description", "tags")
    counts = {}
    errors = []
    for name in names:
        body = document.body(name)
        check_caption_body(body)
        if counter is None:
            raise ValueError("Load both local SDXL tokenizers for exact caption validation.")
        count = counter.count(body)
        counts[name] = count
        if body.strip() and not count.valid:
            errors.append(f"{name.title()}: CLIP-L {count.clip_l}, CLIP-G {count.clip_g} tokens; maximum 77 including BOS/EOS.")
        elif require_complete and not body.strip():
            errors.append(f"{name.title()} section is empty.")
    if errors:
        raise ValueError("\n".join(errors))
    return counts


def selected_bodies(document: CaptionDocument, policy: str, epoch: int = 0) -> tuple[str, ...]:
    """Resolve the text used for a visit after the sampler's epoch update."""
    names = required_sections(policy)
    if policy == "alternate":
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Caption alternation requires a nonnegative epoch.")
        names = ("description" if epoch % 2 == 0 else "tags",)
    result = tuple(document.body(name) for name in names)
    if any(not body.strip() for body in result):
        raise ValueError("Selected training caption section is empty.")
    return result


def prepare_import_caption(text: str, counter: Any, *, get_caption_counter: Callable[[], Any] | None = None) -> str:
    """Import explicitly sectioned captions once the configured tokenizers are ready."""
    empty = CaptionDocument().serialize("both")
    lines = {line.strip() for line in text.removeprefix("\ufeff").splitlines()}
    if not {"**Description**", "**Tags**"} <= lines:
        return empty
    try:
        document = parse_caption(text, "both")
    except ValueError:
        return empty
    if not (document.description or document.tags):
        return empty
    # A configured tokenizer failing to start aborts the batch so it can be
    # retried. A malformed source caption only affects its own image.
    if get_caption_counter is not None:
        counter = get_caption_counter()
    if counter is None:
        return empty
    return document.serialize("both")
