"""Strict caption policies through real tiny SDXL training and exact resume."""
from pathlib import Path
import json

import pytest
from PIL import Image

from test_training import tiny_sdxl_model, legacy_training_config


def strict_dataset(model, tmp_path, monkeypatch, *, images=2, mixed=False):
    from sdxl_trainer import dataset
    from sdxl_trainer.tokens import TokenCounter
    from sdxl_trainer.training import worker
    sizes = [(64, 64), (64, 128)] if mixed else [(64, 64)] * images
    monkeypatch.setattr(dataset, 'BUCKETS', tuple(dict.fromkeys(sizes)))
    old_preflight = worker.preflight
    def tiny_preflight(*args, **kwargs):
        result = old_preflight(*args, **kwargs)
        result.errors = [error for error in result.errors if 'free disk space' not in error and 'CPU floor' not in error]
        return result
    monkeypatch.setattr(worker, 'preflight', tiny_preflight)
    project = dataset.DatasetProject.create(tmp_path/'project')
    counter = TokenCounter.from_model(model)
    project.caption_counter = counter
    paths = []
    for index, size in enumerate(sizes):
        path = tmp_path / f'source-{index}.png'
        Image.new('RGB', size, ('purple', 'green')[index % 2]).save(path)
        paths.append(path)
    project.import_images(paths)
    for entry in project.entries:
        project.save_generated_bodies(entry.id, {'description': ' '.join(['a'] * entry.id),
                                                 'tags': ' '.join(['a'] * (entry.id + 2))})
    finalized = (project.finalize_buckets_in_project(counter)[0].parent if mixed
                 else project.finalize_in_project(counter))
    return project, finalized, counter


def strict_config(model, finalized, output, policy, **overrides):
    values = dict(model_path=str(model), dataset_path=str(finalized), output_dir=str(output),
                  caption_policy=policy, mode='full', train_text_encoder=False, train_vae=False,
                  device='cpu', precision='fp32', optimizer='sgd', batch_size=1,
                  gradient_accumulation_steps=1, max_steps=1, save_every=1,
                  warmup_steps=0, gradient_checkpointing=False, monitor_gpu=False, profile_phases=False)
    values.update(overrides)
    return legacy_training_config(**values)


@pytest.mark.parametrize('policy', ['description', 'tags', 'alternate', 'both'])
@pytest.mark.parametrize('train_text', [False, True], ids=['frozen-text', 'trainable-text'])
def test_every_strict_policy_reaches_unet_and_exports(tiny_sdxl_model, tmp_path, monkeypatch, policy, train_text):
    import torch
    from diffusers import UNet2DConditionModel
    from safetensors.torch import load_file
    from sdxl_trainer.training import worker
    project, finalized, _ = strict_dataset(tiny_sdxl_model, tmp_path, monkeypatch)
    seen = []
    original = UNet2DConditionModel.forward
    def observe(self, sample, timestep, encoder_hidden_states, *args, **kwargs):
        seen.append((encoder_hidden_states.shape[1], kwargs.get('encoder_attention_mask')))
        return original(self, sample, timestep, encoder_hidden_states, *args, **kwargs)
    monkeypatch.setattr(UNet2DConditionModel, 'forward', observe)
    monkeypatch.setattr(worker, '_STOP', False)
    config = strict_config(tiny_sdxl_model, finalized, tmp_path/'run', policy,
                           train_text_encoder=train_text, max_steps=2, cache_frozen_text=True)
    before = {entry.image: project.caption_text(entry.id) for entry in project.entries}
    worker.run(config)
    assert seen == [(154 if policy == 'both' else 77, None)] * 2
    assert (Path(config.output_dir)/'diffusers/model_index.json').is_file()
    assert {entry.image: project.caption_text(entry.id) for entry in project.entries} == before
    metadata = json.loads((Path(config.output_dir)/'checkpoints/step-00000002/checkpoint.json').read_text())
    assert metadata['version'] == 2
    assert metadata['config']['caption_policy'] == policy
    if train_text:
        from transformers import CLIPTextModel, CLIPTextModelWithProjection
        for name, cls in [('text_encoder', CLIPTextModel), ('text_encoder_2', CLIPTextModelWithProjection)]:
            saved = load_file(str(Path(config.output_dir)/f'checkpoints/step-00000002/{name}.safetensors'))
            baseline = cls.from_pretrained(str(tiny_sdxl_model/name), local_files_only=True).state_dict()
            assert any(not torch.equal(value, baseline[key]) for key, value in saved.items()), name
    else:
        cached = list((Path(config.output_dir)/'working/text').glob('*.safetensors'))
        assert cached and all(load_file(str(path))['prompt'].shape[1] == 77 for path in cached)


@pytest.mark.parametrize('mixed', [False, True], ids=['same-size', 'all-buckets'])
def test_alternate_resume_mid_epoch_and_inside_accumulation(tiny_sdxl_model, tmp_path, monkeypatch, mixed):
    import torch
    from safetensors.torch import load_file
    from sdxl_trainer.training import worker
    _, finalized, _ = strict_dataset(tiny_sdxl_model, tmp_path, monkeypatch, mixed=mixed)
    original_select = worker.selected_bodies
    seen = []
    def select(document, policy, epoch=0):
        result = original_select(document, policy, epoch)
        seen.append((epoch, document.description, result))
        assert result == (document.description if epoch % 2 == 0 else document.tags,)
        return result
    monkeypatch.setattr(worker, 'selected_bodies', select)
    original_emit = worker.emit
    def stop_first(kind, **values):
        original_emit(kind, **values)
        if kind == 'progress' and values['step'] == 1:
            worker.request_stop()
    monkeypatch.setattr(worker, 'emit', stop_first)
    monkeypatch.setattr(worker, '_STOP', False)
    config = strict_config(tiny_sdxl_model, finalized, tmp_path/'resumed', 'alternate',
                           gradient_accumulation_steps=3, max_steps=3, precompute_frozen_cache=True)
    worker.run(config)
    checkpoint = Path(config.output_dir)/'checkpoints/step-00000001'
    info = json.loads((checkpoint/'checkpoint.json').read_text())
    assert (info['epoch'], info['batch_cursor']) == (1, 1)
    assert [epoch for epoch, _, _ in seen] == [0, 0, 1]
    monkeypatch.setattr(worker, 'emit', original_emit)
    monkeypatch.setattr(worker, '_STOP', False)
    config.resume_from = str(checkpoint)
    worker.run(config)
    resumed_visits = seen[:]
    seen.clear()
    config.resume_from = ''
    config.output_dir = str(tmp_path/'straight')
    worker.run(config)
    assert seen == resumed_visits
    assert [epoch for epoch, _, _ in seen] == [0, 0, 1, 1, 2, 2, 3, 3, 4]
    resumed = load_file(str(tmp_path/'resumed/checkpoints/step-00000003/unet.safetensors'))
    straight = load_file(str(tmp_path/'straight/checkpoints/step-00000003/unet.safetensors'))
    for name, tensor in resumed.items():
        torch.testing.assert_close(tensor, straight[name], rtol=0, atol=0)


def test_one_image_alternates_each_visit_not_each_optimizer_step(tiny_sdxl_model, tmp_path, monkeypatch):
    from sdxl_trainer.training import worker
    _, finalized, _ = strict_dataset(tiny_sdxl_model, tmp_path, monkeypatch, images=1)
    original_select = worker.selected_bodies
    seen = []
    def select(document, policy, epoch=0):
        result = original_select(document, policy, epoch)
        seen.append((epoch, result))
        return result
    monkeypatch.setattr(worker, 'selected_bodies', select)
    monkeypatch.setattr(worker, '_STOP', False)
    config = strict_config(tiny_sdxl_model, finalized, tmp_path/'run', 'alternate', gradient_accumulation_steps=4)
    worker.run(config)
    assert seen == [(0, ('a',)), (1, ('a a a',)), (2, ('a',)), (3, ('a a a',))]


def test_caption_validation_rejects_forged_counts_before_run_output(tiny_sdxl_model, tmp_path, monkeypatch):
    from sdxl_trainer.training import worker
    _, finalized, _ = strict_dataset(tiny_sdxl_model, tmp_path, monkeypatch)
    manifest_file = finalized/'manifest.json'
    manifest = json.loads(manifest_file.read_text())
    manifest['entries'][0]['caption_sections']['description']['tokens']['clip_l'] += 1
    manifest_file.write_text(json.dumps(manifest))
    config = strict_config(tiny_sdxl_model, finalized, tmp_path/'never-created', 'both')
    monkeypatch.setattr(worker, '_STOP', False)
    with pytest.raises(ValueError):
        worker.run(config)
    assert not Path(config.output_dir).exists()
