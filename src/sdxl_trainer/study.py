"""Read-only analysis of the prepared images and caption bodies in a draft."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
import re

from .caption_policy import CaptionDocument, required_sections
from .dataset import DatasetProject


Size = tuple[int, int]
Span = tuple[int, int]
Cancellation = Callable[[], bool]
_TAG = re.compile(r"[^,，;；\n]+")
_WORD = re.compile(r"\w+")
_ATOM = re.compile(r"\w+|\s+|[^\w\s]")


def _never_cancelled() -> bool:
    return False


def _check(cancelled: Cancellation) -> None:
    if cancelled():
        raise CancelledError()


def _key(text: str) -> str:
    return " ".join(text.split()).casefold()


@dataclass(frozen=True)
class StudyRow:
    id: int
    image: str
    path: Path
    size: Size
    fingerprint: str
    description: str
    tags: str
    locked: bool
    error: str
    incomplete_reason: str


@dataclass(frozen=True)
class Bucket:
    size: Size
    entries: int
    distinct: int
    percent: float
    batches: int


@dataclass(frozen=True)
class Frequency:
    text: str
    description: int
    tags: int
    entries: int
    percent: float
    distinct: int


@dataclass(frozen=True)
class Match:
    row: StudyRow
    description_spans: tuple[Span, ...]
    tag_spans: tuple[Span, ...]


@dataclass(frozen=True)
class CopyGroup:
    rows: tuple[StudyRow, ...]
    descriptions: int
    tag_lists: int
    variants: int


def build_study(project: DatasetProject, batch_size: int, *,
                overrides: Mapping[int, CaptionDocument] | None = None,
                cancelled: Cancellation = _never_cancelled) -> StudyReport:
    """Capture an in-memory report. Optional pending editor values are never saved."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Micro-batch size must be a positive integer.")
    _check(cancelled)
    rows = []
    buckets = defaultdict(list)
    for entry in tuple(project.entries):
        _check(cancelled)
        error = ""
        try:
            document = project.caption_document_for_entry(entry)
        except (OSError, ValueError) as exc:
            error = f"Unreadable caption {entry.caption}: {exc}"
            document = CaptionDocument()
        if overrides and entry.id in overrides:
            document = overrides[entry.id]
        size = (entry.width, entry.height)
        row = StudyRow(entry.id, entry.image, project.image_dir / entry.image, size,
                       entry.image_sha256, document.description, document.tags, entry.caption_locked,
                       error, entry.caption_incomplete_reason)
        rows.append(row)
        buckets[size].append(row)
    stats = []
    for size, members in sorted(buckets.items()):
        count = len(members)
        stats.append(Bucket(size, count, len({r.fingerprint for r in members}),
                            count * 100 / len(rows), (count + batch_size - 1) // batch_size))
    return StudyReport(tuple(rows), tuple(stats), len({r.fingerprint for r in rows}), batch_size)


def _tag_spans(text: str):
    for segment in _TAG.finditer(text):
        raw = segment.group()
        value = raw.strip()
        if value:
            start = segment.start() + len(raw) - len(raw.lstrip())
            yield value, (start, start + len(value))


def _ngrams(text: str):
    # Adjacent words separated by whitespace. Punctuation ends a phrase.
    starts = []
    end = 0
    for word in _WORD.finditer(text):
        if not text[end:word.start()].isspace():
            starts.clear()
        starts.append(word.start())
        starts = starts[-3:]
        end = word.end()
        for start in starts[:-1]:
            yield text[start:end]


class _DescriptionMatcher:
    """Match many literal phrases in one pass, including nested and overlapping hits."""

    def __init__(self, keys: Iterable[str], cancelled: Cancellation):
        self.trie = {}
        for key in keys:
            _check(cancelled)
            node = self.trie
            for part in _ATOM.finditer(key):
                node = node.setdefault(part.group(), {})
            node[None] = key

    def hits(self, text: str):
        # Keep spans in the original caption, even if case-folding changes length.
        folded = text.casefold()
        offsets = None
        if len(folded) != len(text):
            offsets = [index for index, char in enumerate(text) for _ in char.casefold()]
        active = []
        for atom in _ATOM.finditer(folded):
            value = " " if atom.group().isspace() else atom.group()
            active.append((self.trie, atom.start()))
            following = []
            for node, start in active:
                child = node.get(value)
                if child is not None:
                    if None in child:
                        end = atom.end()
                        span = (start, end) if offsets is None else (offsets[start], offsets[end - 1] + 1)
                        yield child[None], span
                    following.append((child, start))
            active = following


def _candidate_terms(rows, section, cancelled):
    description_counts = Counter()
    terms = set()
    for row in rows:
        _check(cancelled)
        if section != "description":
            terms.update(_key(tag) for tag, _ in _tag_spans(row.tags))
        if section != "tags":
            description_counts.update(_key(phrase) for phrase in _ngrams(row.description))
    terms.update(key for key, count in description_counts.items() if count >= 2)
    return terms


def _active_sections(section):
    if section not in ("description", "tags", "both"):
        raise ValueError("Choose a caption section or both.")
    return section != "tags", section != "description"


@dataclass(frozen=True)
class StudyReport:
    rows: tuple[StudyRow, ...]
    buckets: tuple[Bucket, ...]
    distinct_count: int
    batch_size: int

    def _scope(self, size):
        return self.rows if size is None else tuple(row for row in self.rows if row.size == size)

    def issues(self, policy: str, size: Size | None = None, *,
               cancelled: Cancellation = _never_cancelled) -> tuple[tuple[StudyRow, str], ...]:
        sections = required_sections(policy)
        issues = []
        for row in self._scope(size):
            _check(cancelled)
            notes = []
            if row.error:
                notes.append(row.error)
            else:
                for name in ("description", "tags"):
                    if not getattr(row, name).strip():
                        scope = "" if name in sections else " (required to finalize)"
                        notes.append(f"Missing {name.title()}{scope}")
            if row.incomplete_reason:
                notes.append(row.incomplete_reason)
            if notes:
                issues.append((row, " · ".join(notes)))
        return tuple(issues)

    def copy_groups(self, policy: str, size: Size | None = None, *,
                    cancelled: Cancellation = _never_cancelled) -> tuple[CopyGroup, ...]:
        required_sections(policy)
        groups = defaultdict(list)
        for row in self._scope(size):
            _check(cancelled)
            groups[row.fingerprint].append(row)
        result = []
        for rows in groups.values():
            _check(cancelled)
            bodies = {(_key(row.description), _key(row.tags)) for row in rows}
            descriptions = len({d for d, _ in bodies if d})
            tags = len({t for _, t in bodies if t})
            if policy == "both":
                variants = sum(bool(d and t) for d, t in bodies)
            elif policy == "alternate":
                variants = min(descriptions, tags)
            else:
                variants = descriptions if policy == "description" else tags
            result.append(CopyGroup(tuple(rows), descriptions, tags, variants))
        return tuple(sorted(result, key=lambda group: (-len(group.rows), group.rows[0].id)))

    def frequencies(self, section: str, query: str = "", size: Size | None = None, *,
                    cancelled: Cancellation = _never_cancelled) -> list[Frequency]:
        descriptions, tags = _active_sections(section)
        rows = self._scope(size)
        key = _key(query)
        terms = {key} if key else _candidate_terms(rows, section, cancelled)
        if not terms:
            return []
        matcher = _DescriptionMatcher(terms, cancelled) if descriptions else None
        desc_totals = Counter()
        tag_totals = Counter()
        entries = Counter()
        fingerprints = defaultdict(set)
        originals = {}
        for row in rows:
            _check(cancelled)
            present = set()
            if matcher:
                for term, (start, end) in matcher.hits(row.description):
                    desc_totals[term] += 1
                    present.add(term)
                    originals.setdefault(term, row.description[start:end])
            if tags:
                for tag, _ in _tag_spans(row.tags):
                    term = _key(tag)
                    if term in terms:
                        tag_totals[term] += 1
                        present.add(term)
                        originals.setdefault(term, tag)
            for term in present:
                entries[term] += 1
                fingerprints[term].add(row.fingerprint)
        result = [Frequency(originals[term], desc_totals[term], tag_totals[term], count,
                            100 * count / len(rows), len(fingerprints[term]))
                  for term, count in entries.items()]
        return sorted(result, key=lambda f: (-(f.description + f.tags), -f.entries, _key(f.text)))

    def matches(self, section: str, text: str, size: Size | None = None, *,
                cancelled: Cancellation = _never_cancelled) -> list[Match]:
        descriptions, tags = _active_sections(section)
        key = _key(text)
        if not key:
            return []
        matcher = _DescriptionMatcher([key], cancelled) if descriptions else None
        matches = []
        for row in self._scope(size):
            _check(cancelled)
            desc_spans = tuple(span for _, span in matcher.hits(row.description)) if matcher else ()
            tag_spans = tuple(span for value, span in _tag_spans(row.tags) if _key(value) == key) if tags else ()
            if desc_spans or tag_spans:
                matches.append(Match(row, desc_spans, tag_spans))
        return matches
