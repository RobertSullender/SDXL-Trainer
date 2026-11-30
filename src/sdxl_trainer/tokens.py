"""Exact, offline SDXL caption counts for its two local CLIP tokenizers."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import re
from typing import Any
import unicodedata


_COMMAS = ",，、"
_WORD_SPAN = re.compile(rf"[^\s{_COMMAS}]+")
_COMMA_BOUNDARY_SLACK = 8
TOKENIZER_ENGINE_VERSION = "0.22.2"
TOKENIZER_DESCRIPTOR_VERSION = 1


class PortableCLIPTokenizer:
    """The same serialized Rust tokenizer in the GUI and training worker.

    No Transformers, Torch, model weights or network are needed to count text.
    The optional tensor conversion imports Torch only when explicitly requested
    by a training caller.
    """

    model_max_length = 77

    def __init__(self, descriptor: dict[str, Any]):
        try:
            import tokenizers
        except ImportError as exc:
            raise RuntimeError("The bundled exact caption tokenizer is unavailable. Reinstall SDXL-Trainer.") from exc
        if tokenizers.__version__ != TOKENIZER_ENGINE_VERSION:
            raise RuntimeError(f"Exact caption editing requires tokenizers {TOKENIZER_ENGINE_VERSION}; found {tokenizers.__version__}.")
        if not isinstance(descriptor, dict) or not isinstance(descriptor.get("backend"), str):
            raise ValueError("Invalid serialized CLIP tokenizer.")
        self._tokenizer = tokenizers.Tokenizer.from_str(descriptor["backend"])
        self._tokenizer.no_padding()
        self._tokenizer.no_truncation()
        self.bos_token_id = descriptor.get("bos_token_id")
        self.eos_token_id = descriptor.get("eos_token_id")
        self.pad_token_id = descriptor.get("pad_token_id")
        if any(type(value) is not int or value < 0
               for value in (self.bos_token_id, self.eos_token_id, self.pad_token_id)):
            raise ValueError("CLIP tokenizer must define valid BOS/EOS/padding IDs.")
        if self._tokenizer.encode("", add_special_tokens=True).ids != [self.bos_token_id, self.eos_token_id]:
            raise ValueError("Serialized CLIP tokenizer does not add the expected BOS/EOS pair.")
        self.bos_token = self._tokenizer.id_to_token(self.bos_token_id)
        self.eos_token = self._tokenizer.id_to_token(self.eos_token_id)
        self.pad_token = self._tokenizer.id_to_token(self.pad_token_id)

    def to_descriptor(self) -> dict[str, Any]:
        return {"backend": self._tokenizer.to_str(), "bos_token_id": self.bos_token_id,
                "eos_token_id": self.eos_token_id, "pad_token_id": self.pad_token_id}

    def __call__(self, text: str, *, add_special_tokens: bool = True,
                 truncation: bool = False, padding: bool | str = False,
                 max_length: int | None = None, return_tensors: str | None = None,
                 **_ignored):
        if not isinstance(text, str):
            raise TypeError("Caption must be text.")
        ids = self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids
        limit = self.model_max_length if max_length is None else max_length
        if truncation and len(ids) > limit:
            # Strict caption paths never request truncation. Supporting this
            # familiar call shape is useful only for tokenizer parity checks.
            ids = ids[:limit]
            if add_special_tokens and ids:
                ids[-1] = self.eos_token_id
        if padding == "max_length":
            if len(ids) > limit:
                raise ValueError("Caption exceeds the requested tokenizer window.")
            ids += [self.pad_token_id] * (limit - len(ids))
        if return_tensors is not None:
            if return_tensors != "pt":
                raise ValueError("Only PyTorch tokenizer tensors are supported.")
            import torch
            ids = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": ids}

    def decode(self, ids, **_ignored):
        return self._tokenizer.decode(list(ids), skip_special_tokens=False)


@dataclass(frozen=True)
class TokenCounts:
    clip_l: int
    clip_g: int
    max_length: int = 77

    @property
    def valid(self) -> bool:
        """Whether both streams fit in a single native CLIP window."""
        return self.clip_l <= self.max_length and self.clip_g <= self.max_length

    @property
    def chunks(self) -> int:
        """Common number of 77-token windows (75 content tokens each)."""
        content = max(self.clip_l, self.clip_g) - 2
        return max(1, (content + (self.max_length - 3)) // (self.max_length - 2))

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def tokenizer_fingerprint(directory: Path) -> str:
    """Hash the tokenizer assets, not the model weights or their location."""
    digest = hashlib.sha256()
    files = sorted(p for p in directory.iterdir() if p.is_file())
    if not files:
        raise ValueError(f"No tokenizer files in {directory}")
    for file in files:
        digest.update(file.name.encode("utf-8"))
        digest.update(b"\0")
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


class TokenCounter:
    """Count the full text, including BOS and EOS, with both SDXL tokenizers.

    Use truncate() when preparing a body that must fit one training window.
    The editor and training worker use the same tokenizer descriptors.
    """

    def __init__(self, tokenizer_one: Any, tokenizer_two: Any, *,
                 metadata: dict[str, Any] | None = None):
        self.tokenizer_one = tokenizer_one
        self.tokenizer_two = tokenizer_two
        lengths = [int(getattr(t, "model_max_length", 77))
                   for t in (tokenizer_one, tokenizer_two)]
        if lengths != [77, 77]:
            raise ValueError("SDXL training requires two CLIP tokenizers with a 77-token context.")
        self.max_length = 77
        self.metadata = metadata or {"max_length": 77, "special_tokens_included": True}

    @classmethod
    def from_model(cls, model_path: str | Path) -> "TokenCounter":
        model = Path(model_path).expanduser().resolve(strict=True)
        paths = [model / "tokenizer", model / "tokenizer_2"]
        if any(not p.is_dir() for p in paths):
            raise ValueError("Select a local Diffusers SDXL folder containing tokenizer and tokenizer_2.")
        try:
            from transformers import CLIPTokenizer
        except ImportError as exc:
            raise RuntimeError("Exact counting needs the local training runtime (transformers).") from exc
        tokenizers = [CLIPTokenizer.from_pretrained(str(path), local_files_only=True) for path in paths]
        metadata = {
            "max_length": 77,
            "special_tokens_included": True,
            "tokenizer_sha256": tokenizer_fingerprint(paths[0]),
            "tokenizer_2_sha256": tokenizer_fingerprint(paths[1]),
            "tokenizer_engine": "tokenizers",
            "tokenizer_engine_version": TOKENIZER_ENGINE_VERSION,
        }
        result = cls(*tokenizers, metadata=metadata)
        # Training also uses these portable backends rather than a separate
        # Python preprocessing path, making live editor limits authoritative.
        return cls.from_descriptor(result.to_descriptor())

    def to_descriptor(self) -> dict[str, Any]:
        """Export tokenizer assets only, never model weights or source paths."""
        descriptors = []
        for tokenizer in (self.tokenizer_one, self.tokenizer_two):
            if isinstance(tokenizer, PortableCLIPTokenizer):
                descriptor = tokenizer.to_descriptor()
            else:
                backend = getattr(tokenizer, "backend_tokenizer", None)
                if backend is None:
                    backend = getattr(tokenizer, "_tokenizer", None)
                if not hasattr(backend, "to_str"):
                    raise ValueError("Configured runtime cannot export exact tokenizer backends. Use the supported local runtime.")
                descriptor = {"backend": backend.to_str(), "bos_token_id": tokenizer.bos_token_id,
                              "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id}
            descriptors.append(descriptor)
        return {"version": TOKENIZER_DESCRIPTOR_VERSION, "engine_version": TOKENIZER_ENGINE_VERSION,
                "max_length": 77, "metadata": dict(self.metadata), "tokenizers": descriptors}

    @classmethod
    def from_descriptor(cls, descriptor: dict[str, Any]) -> "TokenCounter":
        if (not isinstance(descriptor, dict) or descriptor.get("version") != TOKENIZER_DESCRIPTOR_VERSION
                or descriptor.get("engine_version") != TOKENIZER_ENGINE_VERSION
                or descriptor.get("max_length") != 77
                or not isinstance(descriptor.get("tokenizers"), list)
                or len(descriptor["tokenizers"]) != 2
                or not isinstance(descriptor.get("metadata"), dict)):
            raise ValueError("Invalid or incompatible exact-tokenizer descriptor.")
        tokenizers = [PortableCLIPTokenizer(value) for value in descriptor["tokenizers"]]
        return cls(*tokenizers, metadata=dict(descriptor["metadata"]))

    def count(self, text: str) -> TokenCounts:
        if not isinstance(text, str):
            raise TypeError("Caption must be text.")
        counts = [len(tokenizer(text, add_special_tokens=True, truncation=False,
                                padding=False, verbose=False)["input_ids"])
                  for tokenizer in (self.tokenizer_one, self.tokenizer_two)]
        return TokenCounts(*counts, self.max_length)

    def truncate(self, text: str) -> str:
        """Fit both CLIP windows using a prefix of the original caption."""
        if self.count(text).valid:
            return text

        word_ends = [match.end() for match in _WORD_SPAN.finditer(text)]
        end = self._fitting_prefix_end(text, word_ends)
        if not end:
            # An unbroken first span can still contain many BPE tokens. Keep
            # the original characters, without decoding a partial byte token.
            limit = word_ends[0] if word_ends else len(text)
            character_ends = [offset for offset in range(1, limit + 1)
                              if _can_end_unicode_prefix(text, offset)]
            end = self._fitting_prefix_end(text, character_ends)

        prefix = _caption_prefix(text, end)
        counts = self.count(prefix)
        if not prefix.strip() or not counts.valid:
            # Separator cleanup can empty an otherwise valid punctuation
            # caption or change the tokenization near the cutoff.
            prefix = text[:end]
            counts = self.count(prefix)
        if not prefix.strip() or not counts.valid:
            raise ValueError("No nonempty caption prefix fits both 77-token windows.")

        # Prefer a complete comma-delimited phrase near the limit. A distant
        # comma in a long sentence should not discard most of the useful text.
        comma = max(text.rfind(separator, 0, len(prefix) + 1) for separator in _COMMAS)
        if comma >= 0:
            complete = _caption_prefix(text, comma)
            if complete:
                complete_counts = self.count(complete)
                tokens_lost = max(counts.clip_l, counts.clip_g) - max(complete_counts.clip_l, complete_counts.clip_g)
                if complete_counts.valid and tokens_lost <= _COMMA_BOUNDARY_SLACK:
                    return complete
        return prefix

    def _fitting_prefix_end(self, text: str, ends: list[int]) -> int:
        first_overflow = bisect_left(ends, True, key=lambda end: not self.count(text[:end]).valid)
        return ends[first_overflow - 1] if first_overflow else 0


def append_caption_to_fit(counter: TokenCounter, existing: str, generated: str) -> str:
    """Keep the existing body and append as many complete generated words as fit."""
    addition = " ".join(generated.split()).lstrip(", ")
    if not addition:
        return existing
    if not existing.strip():
        return counter.truncate(addition)
    existing_end = existing.rstrip()
    prefix = existing_end + (" " if existing_end.endswith(",") else ", ")
    if counter.count(prefix + addition).valid:
        return prefix + addition
    # Work forwards so even the last accepted word is checked with its comma
    # and original context. At most one native window of words can fit.
    fitted = existing
    for word in re.finditer(r"\S+", addition):
        candidate = prefix + addition[:word.end()].rstrip(",")
        if not counter.count(candidate).valid:
            break
        fitted = candidate
    return fitted


def _can_end_unicode_prefix(text: str, offset: int) -> bool:
    if offset == len(text):
        return True
    following = text[offset]
    return (text[offset - 1] != "\u200d" and following != "\u200d"
            and not unicodedata.category(following).startswith("M")
            and not "\U0001f3fb" <= following <= "\U0001f3ff")


def _caption_prefix(text: str, end: int) -> str:
    while end and (text[end - 1].isspace() or text[end - 1] in _COMMAS):
        end -= 1
    return text[:end]
