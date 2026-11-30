"""Actual CLIP models validate strict windows, explicit Both and gradients."""
import json

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('transformers')
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
from sdxl_trainer.training.long_prompt import encode_caption_body, combine_caption_bodies, batch_caption_conditioning


@pytest.fixture
def clips(tmp_path):
    torch.manual_seed(3)
    (tmp_path/'vocab.json').write_text(json.dumps({'<|startoftext|>': 0, '<|endoftext|>': 1, 'a</w>': 2, 'b</w>': 3}))
    (tmp_path/'merges.txt').write_text('#version: 0.2\n')
    tokenizers = tuple(CLIPTokenizer(str(tmp_path/'vocab.json'), str(tmp_path/'merges.txt'), model_max_length=77) for _ in range(2))
    first_encoder = CLIPTextModel(CLIPTextConfig(vocab_size=4, hidden_size=8, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=77, bos_token_id=0, eos_token_id=1, pad_token_id=1))
    second_encoder = CLIPTextModelWithProjection(CLIPTextConfig(vocab_size=4, hidden_size=12, intermediate_size=24, num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=77, projection_dim=12, bos_token_id=0, eos_token_id=1, pad_token_id=1))
    first_encoder.eval(); second_encoder.eval()
    return tokenizers, (first_encoder, second_encoder)


@pytest.mark.parametrize('content', [1, 74, 75])
def test_body_exactly_matches_native_sdxl_without_truncation(clips, content):
    tokenizers, encoders = clips
    text = ' '.join(['a'] * content)
    actual, pooled = encode_caption_body(text, tokenizers, encoders, 'cpu')
    direct = []
    with torch.no_grad():
        for tokenizer, encoder in zip(tokenizers, encoders):
            ids = tokenizer(text, padding='max_length', max_length=77, truncation=False, return_tensors='pt').input_ids
            result = encoder(ids, output_hidden_states=True, return_dict=True)
            direct.append(result.hidden_states[-2])
            if getattr(result, 'text_embeds', None) is not None:
                expected_pooled = result.text_embeds
    assert actual.shape == (1, 77, 20)
    assert torch.equal(actual.detach(), torch.cat(direct, dim=-1))
    assert torch.equal(pooled.detach(), expected_pooled)


@pytest.mark.parametrize('text', [' '.join(['a'] * 76), ' '.join(['a'] * 1024), '<|startoftext|> a', 'a <|endoftext|>', '', '   '])
def test_invalid_body_fails_before_either_encoder_runs(clips, text):
    tokenizers, encoders = clips
    calls = []
    hooks = [encoder.register_forward_pre_hook(lambda *_: calls.append(True)) for encoder in encoders]
    try:
        with pytest.raises(ValueError):
            encode_caption_body(text, tokenizers, encoders, 'cpu')
    finally:
        for hook in hooks:
            hook.remove()
    assert calls == []


def test_both_keeps_independent_windows_description_pool_and_tag_gradients(clips):
    tokenizers, encoders = clips
    description = encode_caption_body('a a', tokenizers, encoders, 'cpu')
    tags = encode_caption_body('b b', tokenizers, encoders, 'cpu')
    prompt, pooled = combine_caption_bodies([description, tags])
    assert prompt.shape == (1, 154, 20)
    assert torch.equal(prompt[:, :77], description[0])
    assert torch.equal(prompt[:, 77:], tags[0])
    assert pooled is description[1]
    assert not torch.equal(pooled, tags[1])
    prompt[:, 77:, :].square().sum().backward()
    for encoder in encoders:
        grad = encoder.get_input_embeddings().weight.grad
        assert grad is not None and torch.count_nonzero(grad[3]).item() > 0
        assert torch.count_nonzero(grad[2]).item() == 0


@pytest.mark.parametrize('bodies', [1, 2])
def test_batch_has_only_policy_windows_no_invented_padding(clips, bodies):
    tokenizers, encoders = clips
    a = encode_caption_body('a', tokenizers, encoders, 'cpu')
    b = encode_caption_body('b', tokenizers, encoders, 'cpu')
    first = combine_caption_bodies([a] if bodies == 1 else [a, b])
    second = combine_caption_bodies([b] if bodies == 1 else [b, a])
    prompt, pooled, mask = batch_caption_conditioning([first, second])
    assert prompt.shape == (2, 77 * bodies, 20)
    assert pooled.shape == (2, 12)
    assert mask is None
    assert torch.equal(prompt[:1], first[0]) and torch.equal(prompt[1:], second[0])


def test_arbitrary_window_counts_and_mixed_policy_batches_are_rejected(clips):
    tokenizers, encoders = clips
    body = encode_caption_body('a', tokenizers, encoders, 'cpu')
    both = combine_caption_bodies([body, body])
    for invalid in ([], [body] * 3):
        with pytest.raises(ValueError):
            combine_caption_bodies(invalid)
    with pytest.raises(ValueError, match='uniform'):
        batch_caption_conditioning([body, both])
    with pytest.raises(ValueError):
        batch_caption_conditioning([(body[0].repeat(1, 3, 1), body[1])])
