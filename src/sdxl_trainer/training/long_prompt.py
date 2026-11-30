"""Strict SDXL caption-body conditioning.

Every body is encoded in one native 77-position CLIP window. Both mode combines
exactly two independent bodies, Description then Tags, and uses Description's
CLIP-G pooled embedding. No text is truncated or divided into arbitrary chunks.
"""
from __future__ import annotations

import torch
from .config import CAPTION_ENCODING_VERSION

WINDOW = 77
CONTENT_TOKENS = WINDOW - 2
CACHE_VERSION = CAPTION_ENCODING_VERSION


def _content_ids(tokenizer, text: str) -> list[int]:
    ids = tokenizer(text, add_special_tokens=False, truncation=False, padding=False, verbose=False)["input_ids"]
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    if not isinstance(ids, list) or any(type(token) is not int for token in ids):
        raise ValueError("CLIP tokenizer must return a single list of token IDs.")
    if any(token in {tokenizer.bos_token_id, tokenizer.eos_token_id} for token in ids):
        raise ValueError("Caption bodies must not contain reserved CLIP start/end markers.")
    if len(ids) > CONTENT_TOKENS:
        raise ValueError("Caption body exceeds 77 tokens including start and end tokens; edit or explicitly trim it before training.")
    return ids


def _window_ids(tokenizer, content: list[int]) -> list[int]:
    if len(content) > CONTENT_TOKENS:
        raise ValueError("A CLIP window cannot contain more than 75 content tokens.")
    bos, eos, pad = tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id
    if any(type(value) is not int for value in (bos, eos, pad)):
        raise ValueError("Both CLIP tokenizers must define BOS, EOS and padding token IDs.")
    return [bos, *content, eos] + [pad] * (CONTENT_TOKENS - len(content))


def encode_caption_body(text: str, tokenizers, encoders, device):
    """Encode one validated body without losing any content or autograd links.

    Tokenizers are the same portable backends used by TokenCounter. Callers
    control no_grad and autocast. Each stream keeps SDXL's penultimate hidden
    states; CLIP-G supplies the projected pooled text embedding.
    """
    if not isinstance(text, str) or not text.strip() or len(tokenizers) != 2 or len(encoders) != 2:
        raise ValueError("A nonempty caption body and exactly two SDXL tokenizers and encoders are required.")
    # Validate both streams before running either encoder.
    streams = [_content_ids(tokenizer, text) for tokenizer in tokenizers]
    encoded = []
    pooled = None
    for index, (tokenizer, encoder, ids) in enumerate(zip(tokenizers, encoders, streams)):
        encoder_device = next(encoder.parameters()).device
        input_ids = torch.tensor([_window_ids(tokenizer, ids)], dtype=torch.long, device=encoder_device)
        result = encoder(input_ids, output_hidden_states=True, return_dict=True)
        encoded.append(result.hidden_states[-2].to(device))
        if index == 1:
            pooled = getattr(result, "text_embeds", None)
    if pooled is None:
        raise ValueError("CLIP-G did not produce projected pooled text embeddings.")
    return torch.cat(encoded, dim=-1), pooled.to(device)


def combine_caption_bodies(results):
    """Combine one body or Description/Tags; pooled conditioning comes first."""
    if len(results) not in (1, 2):
        raise ValueError("Strict SDXL conditioning requires one body or Description and Tags.")
    first_prompt, first_pooled = results[0]
    for prompt, pooled in results:
        if (prompt.ndim != 3 or tuple(prompt.shape[:2]) != (1, WINDOW)
                or prompt.shape[2] != first_prompt.shape[2]
                or pooled.ndim != 2 or pooled.shape[0] != 1 or pooled.shape != first_pooled.shape):
            raise ValueError("Invalid native caption-body conditioning shape.")
    return torch.cat([prompt for prompt, _ in results], dim=1), first_pooled


def batch_caption_conditioning(results):
    """Stack uniform strict conditioning; no invented padding windows are used."""
    if not results:
        raise ValueError("A prompt batch must contain at least one caption.")
    first_prompt, first_pooled = results[0]
    if first_prompt.ndim != 3 or first_prompt.shape[0] != 1 or first_prompt.shape[1] not in (WINDOW, 2 * WINDOW):
        raise ValueError("Strict SDXL conditioning must contain one or two native windows.")
    for prompt, pooled in results:
        if prompt.shape != first_prompt.shape or pooled.shape != first_pooled.shape or pooled.ndim != 2 or pooled.shape[0] != 1:
            raise ValueError("Caption policies must have a uniform conditioning shape within a batch.")
    return torch.cat([prompt for prompt, _ in results], dim=0), torch.cat([pooled for _, pooled in results], dim=0), None
