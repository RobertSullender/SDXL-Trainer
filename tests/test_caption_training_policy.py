"""Project sharing and strict run validation, without loading model weights."""
import hashlib
import json
from pathlib import Path

import pytest

from sdxl_trainer.caption_policy import POLICY_VERSION, CaptionDocument, LABELS, caption_format
from sdxl_trainer.dataset import DatasetProject
from sdxl_trainer.project_training import (SHARED_TRAINING_FIELDS, load_project_training_profiles,
                                         save_project_training_settings)
from sdxl_trainer.tokens import TokenCounts
from sdxl_trainer.training.config import (TrainingConfig, fast_training_settings,
                                         validate_dataset_captions)
from sdxl_trainer.training.worker import _config_identity, validate_resume_identity


class WordCounter:
    metadata = {'tokenizer_sha256': 'one', 'tokenizer_2_sha256': 'two', 'tokenizer_engine_version': 'test'}

    def count(self, text):
        return TokenCounts(len(text.split()) + 2, len(text.split()) + 2)


def manifest_for(tmp_path, document, policy, counter):
    text = document.serialize(policy)
    (tmp_path/'Img-1.txt').write_text(text)
    sections = ('standard',) if caption_format(policy) == 'standard' else ('description', 'tags')
    return {'caption_policy_version': POLICY_VERSION, 'caption_format': caption_format(policy),
            'tokenizers': counter.metadata.copy(), 'entries': [{'image': 'Img-1.png', 'caption': 'Img-1.txt',
                'tokens': counter.count(text).to_dict(),
                'caption_sections': {name: {'tokens': counter.count(document.body(name)).to_dict(),
                                           'sha256': hashlib.sha256(document.body(name).encode()).hexdigest()}
                                     for name in sections}}]}


def test_four_policies_are_explicit_and_fast_defaults_preserve_them():
    assert tuple(TrainingConfig.__dataclass_fields__['caption_policy'].metadata['choices']) == tuple(LABELS)
    assert TrainingConfig().caption_policy == 'description'
    assert 'caption_policy' in SHARED_TRAINING_FIELDS
    for mode in ('lora', 'full'):
        assert 'caption_policy' not in fast_training_settings(mode)
    identities = [json.dumps(_config_identity(TrainingConfig(caption_policy=policy)), sort_keys=True) for policy in LABELS]
    assert len(set(identities)) == 4
    assert "standard" not in LABELS
    with pytest.raises(ValueError, match="retired Standard"):
        TrainingConfig.from_dict({"caption_policy": "standard"})
    with pytest.raises(ValueError, match='removed chunked/native'):
        TrainingConfig.from_dict({'caption_mode': 'chunked'})


def test_project_profile_shares_policy_and_keeps_other_method_controls(tmp_path):
    project = DatasetProject.create(tmp_path/'project')
    config = TrainingConfig(caption_policy='both', learning_rate=.0002)
    save_project_training_settings(project, config, mode_profiles={'full': {'learning_rate': .000001, 'max_steps': 70}})
    active, profiles, _ = load_project_training_profiles(project)
    assert active.caption_policy == 'both'
    assert profiles == {'full': {'learning_rate': .000001, 'max_steps': 70}}
    with pytest.raises(ValueError, match='Invalid controls'):
        save_project_training_settings(project, config, mode_profiles={'full': {'caption_policy': 'standard'}})


@pytest.mark.parametrize("legacy", [{"caption_mode": "chunked"}, {"caption_policy": "standard"}])
def test_old_editable_project_preferences_drop_removed_controls(tmp_path, legacy):
    project = DatasetProject.create(tmp_path/'project')
    values = TrainingConfig(output_dir='/keep/path').to_dict()
    values.pop('caption_policy')
    values.update(legacy)
    values['mode_profiles'] = {'full': {'caption_mode': 'native', 'output_dir': '/keep/full'}}
    path = project.root/'training-settings.json'
    path.write_text(json.dumps(values))
    before = path.read_bytes()
    config, profiles, _ = load_project_training_profiles(project)
    assert config.caption_policy == 'description' and config.output_dir == '/keep/path'
    assert profiles['full'] == {'output_dir': '/keep/full'}
    assert path.read_bytes() == before


def test_legacy_checkpoint_is_rejected_before_any_state_or_output_is_touched(tmp_path):
    checkpoint = tmp_path/'legacy/checkpoints/step-00000001'
    checkpoint.mkdir(parents=True)
    path = checkpoint/'checkpoint.json'
    path.write_text(json.dumps({'version': 1}))
    before = path.read_bytes()
    config = TrainingConfig(resume_from=str(checkpoint), output_dir=str(tmp_path/'new-run'))
    with pytest.raises(ValueError, match='Legacy runs cannot be resumed'):
        validate_resume_identity(config, 'dataset', 'model')
    assert path.read_bytes() == before and not Path(config.output_dir).exists()


@pytest.mark.parametrize('policy', ['description', 'tags', 'alternate', 'both'])
def test_structured_exports_can_be_used_with_compatible_section_policies(tmp_path, policy):
    counter = WordCounter()
    document = CaptionDocument(description='a a', tags='a')
    manifest = manifest_for(tmp_path, document, 'both', counter)
    config = TrainingConfig(dataset_path=str(tmp_path), caption_policy=policy)
    assert validate_dataset_captions(config, counter, manifest) == [document]
    manifest['caption_format'] = 'standard'
    with pytest.raises(ValueError, match='Training requires'):
        validate_dataset_captions(config, counter, manifest)


def test_validation_recounts_bodies_instead_of_trusting_forged_manifest(tmp_path):
    counter = WordCounter()
    document = CaptionDocument(description=' '.join(['a'] * 76), tags='a')
    manifest = manifest_for(tmp_path, document, 'both', counter)
    # The whole-file hash/count may be self-consistent, but a declared section
    # count is not authority for the actual training body's token budget.
    manifest['entries'][0]['caption_sections']['description']['tokens'] = TokenCounts(77, 77).to_dict()
    config = TrainingConfig(dataset_path=str(tmp_path), caption_policy='both')
    with pytest.raises(ValueError, match=r'Img-1.png.*|Description: CLIP-L 78') as captured:
        validate_dataset_captions(config, counter, manifest)
    assert 'Description: CLIP-L 78' in str(captured.value)


def test_counter_engine_and_empty_required_body_are_validated(tmp_path):
    counter = WordCounter()
    document = CaptionDocument(description='a', tags='')
    manifest = manifest_for(tmp_path, document, 'description', counter)
    config = TrainingConfig(dataset_path=str(tmp_path), caption_policy='description')
    with pytest.raises(ValueError, match='Tags section is empty'):
        validate_dataset_captions(config, counter, manifest)
    manifest['tokenizers']['tokenizer_engine_version'] = 'different'
    with pytest.raises(ValueError, match='tokenizer engine'):
        validate_dataset_captions(config, counter, manifest)
