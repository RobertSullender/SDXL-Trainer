import io
import json
import sys

import pytest

from sdxl_trainer import runtime
from sdxl_trainer.tokens import (
    PortableCLIPTokenizer, TOKENIZER_ENGINE_VERSION, TokenCounter, TokenCounts,
    tokenizer_fingerprint,
)


class Tokenizer:
    model_max_length = 77

    def __init__(self, multiplier=1):
        self.multiplier = multiplier
        self.calls = []

    def __call__(self, text, **kwargs):
        self.calls.append(kwargs)
        return {"input_ids": [0] + list(range(len(text.split()) * self.multiplier)) + [1]}


class CharacterTokenizer(Tokenizer):
    def __call__(self, text, **kwargs):
        return {"input_ids": [0] + [2] * len(text) + [1]}


def test_two_tokenizers_count_special_tokens_without_truncation():
    first, second = Tokenizer(), Tokenizer(2)
    count = TokenCounter(first, second).count("one two three")
    assert count == TokenCounts(5, 8)
    assert count.valid
    assert first.calls == [{"add_special_tokens": True, "truncation": False, "padding": False, "verbose": False}]
    assert second.calls == first.calls


def test_exact_limit_and_overflow():
    counter = TokenCounter(Tokenizer(), Tokenizer())
    assert counter.count(" ".join(["word"] * 75)).valid
    assert not counter.count(" ".join(["word"] * 76)).valid
    assert counter.count("").clip_l == 2


def test_both_encoder_limits_matter():
    assert not TokenCounter(Tokenizer(), Tokenizer(2)).count(" ".join(["word"] * 40)).valid


def test_truncate_leaves_caption_at_limit_unchanged():
    counter = TokenCounter(Tokenizer(), Tokenizer())
    caption = "  " + " ".join(["Label"] * 75) + ",\n"
    assert counter.count(caption) == TokenCounts(77, 77)
    assert counter.truncate(caption) == caption


def test_truncate_preserves_whole_words_that_fit_both_encoders():
    counter = TokenCounter(Tokenizer(), Tokenizer(2))
    words = [f"Word{i}" for i in range(40)]
    caption = " ".join(words)
    result = counter.truncate(caption)
    assert result == " ".join(words[:37])
    assert counter.count(result) == TokenCounts(39, 76)
    assert not counter.count(" ".join(words[:38])).valid


@pytest.mark.parametrize("comma_after", [3, 71])
def test_truncate_prefers_nearby_commas_and_keeps_text_after_distant_commas(comma_after):
    counter = TokenCounter(Tokenizer(), Tokenizer())
    phrase = " ".join(["Rose"] * comma_after)
    caption = phrase + ", " + " ".join(["Stem"] * 80)
    expected = phrase if comma_after == 71 else phrase + ", " + " ".join(["Stem"] * 72)
    assert counter.truncate(caption) == expected


def test_truncate_unbroken_caption_keeps_combining_characters_together():
    counter = TokenCounter(CharacterTokenizer(), CharacterTokenizer())
    caption = "e\u0301" * 80
    result = counter.truncate(caption)
    assert result == "e\u0301" * 37
    assert counter.count(result).valid


def test_truncate_keeps_nonempty_prefix_of_separator_only_caption():
    counter = TokenCounter(CharacterTokenizer(), CharacterTokenizer())
    result = counter.truncate("," * 76)
    assert result == "," * 75
    assert counter.count(result).valid


def test_token_runtime_can_count_and_truncate_in_the_same_session(monkeypatch, capsys):
    counter = TokenCounter(Tokenizer(), Tokenizer())
    monkeypatch.setattr(TokenCounter, "from_model", lambda _: counter)
    monkeypatch.setattr(counter, "to_descriptor", lambda: {"fixture": True})
    caption = " ".join(["Word"] * 76)
    requests = [{"text": caption}, {"action": "truncate", "text": caption}, {"text": "Caption"}]
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(map(json.dumps, requests))))

    assert runtime.main(["tokens", "--model", "unused"]) == 0
    ready, before, shortened, after = map(json.loads, capsys.readouterr().out.splitlines())
    assert ready["ready"] is True
    assert ready["descriptor"] == {"fixture": True}
    assert before == TokenCounts(78, 78).to_dict()
    assert shortened == {"text": " ".join(["Word"] * 75)}
    assert after == TokenCounts(3, 3).to_dict()


def test_reject_non_sdxl_context():
    tokenizer = Tokenizer()
    tokenizer.model_max_length = 128
    with pytest.raises(ValueError, match="77-token"):
        TokenCounter(tokenizer, Tokenizer())


def test_fingerprint_depends_on_contents_and_names_not_path(tmp_path):
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()
    for root in (one, two):
        (root / "vocab.json").write_text('{"a":1}')
    assert tokenizer_fingerprint(one) == tokenizer_fingerprint(two)
    (two / "vocab.json").write_text('{"a":2}')
    assert tokenizer_fingerprint(one) != tokenizer_fingerprint(two)


def test_missing_local_model_rejected(tmp_path):
    with pytest.raises(ValueError, match="tokenizer"):
        TokenCounter.from_model(tmp_path)


@pytest.mark.parametrize(('count', 'chunks'), [(2,1),(77,1),(78,2),(152,2),(153,3),(227,3),(228,4)])
def test_common_sdxl_windows_include_all_content_tokens(count, chunks):
    assert TokenCounts(count, 2).chunks == chunks
    assert TokenCounts(2, count).chunks == chunks


def rust_descriptor(*, pad=2, truncate=False):
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import models, normalizers, pre_tokenizers, processors
    backend = tokenizers.Tokenizer(models.WordLevel({
        "[UNK]": 0, "<|startoftext|>": 1, "<|endoftext|>": 2,
        "word": 3, "blue": 4, "shirt": 5, ",": 6,
    }, unk_token="[UNK]"))
    backend.normalizer = normalizers.Sequence([normalizers.NFC(), normalizers.Lowercase()])
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="<|startoftext|> $A <|endoftext|>",
        special_tokens=[("<|startoftext|>", 1), ("<|endoftext|>", 2)],
    )
    if truncate:
        backend.enable_truncation(max_length=4)
        backend.enable_padding(length=4)
    one = {"backend": backend.to_str(), "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 2}
    two = {**one, "pad_token_id": pad}
    return {"version": 1, "engine_version": TOKENIZER_ENGINE_VERSION, "max_length": 77,
            "metadata": {"max_length": 77, "special_tokens_included": True,
                         "tokenizer_sha256": "one", "tokenizer_2_sha256": "two"},
            "tokenizers": [one, two]}


def test_portable_counter_preserves_engine_and_both_padding_ids():
    counter = TokenCounter.from_descriptor(rust_descriptor(pad=0))
    assert counter.count("Blue Shirt") == TokenCounts(4, 4)
    assert counter.tokenizer_one.pad_token_id == 2
    assert counter.tokenizer_two.pad_token_id == 0
    assert counter.count("Blue Shirt") == counter.count("blue shirt")
    restored = TokenCounter.from_descriptor(counter.to_descriptor())
    assert restored.to_descriptor() == counter.to_descriptor()
    assert restored.metadata["tokenizer_sha256"] == "one"
    assert restored.tokenizer_one("word", add_special_tokens=False)["input_ids"] == [3]


def test_portable_backend_disables_serialized_padding_and_truncation():
    counter = TokenCounter.from_descriptor(rust_descriptor(truncate=True))
    caption = " ".join(["word"] * 90)
    assert counter.count(caption) == TokenCounts(92, 92)
    assert counter.count("") == TokenCounts(2, 2)
    ids = counter.tokenizer_one("word", padding="max_length", max_length=77)["input_ids"]
    assert ids == [1, 3, 2] + [2] * 74
    with pytest.raises(ValueError, match="exceeds"):
        counter.tokenizer_one(caption, padding="max_length", max_length=77)


@pytest.mark.parametrize("field,value", [("version", 2), ("engine_version", "different"),
                                         ("max_length", 150), ("tokenizers", []), ("metadata", None)])
def test_portable_descriptor_rejects_incompatible_contract(field, value):
    descriptor = rust_descriptor()
    descriptor[field] = value
    with pytest.raises(ValueError, match="descriptor"):
        TokenCounter.from_descriptor(descriptor)


def test_portable_descriptor_rejects_wrong_special_token_ids():
    descriptor = rust_descriptor()
    descriptor["tokenizers"][0]["bos_token_id"] = 3
    with pytest.raises(ValueError, match="BOS/EOS"):
        TokenCounter.from_descriptor(descriptor)


def test_token_runtime_section_validation_and_errors_do_not_stop_session(monkeypatch, capsys):
    counter = TokenCounter(Tokenizer(), Tokenizer())
    monkeypatch.setattr(TokenCounter, "from_model", lambda _: counter)
    monkeypatch.setattr(counter, "to_descriptor", lambda: {"fixture": True})
    requests = [
        {"action": "caption", "policy": "alternate", "text": "**Description**\nA\n**Tags**\nB"},
        {"action": "caption", "policy": "both", "text": "Missing headers"},
        {"text": "A"},
    ]
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(map(json.dumps, requests))))
    assert runtime.main(["tokens", "--model", "unused"]) == 0
    ready, valid, invalid, count = map(json.loads, capsys.readouterr().out.splitlines())
    assert ready["ready"] is True
    assert valid["sections"]["description"]["clip_l"] == 3
    assert valid["sections"]["tags"]["clip_g"] == 3
    assert "headings are missing" in invalid["error"]
    assert count == TokenCounts(3, 3).to_dict()
