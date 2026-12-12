"""Explicit portable replay contract; this is not the original history audit."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import argparse
import sys

TRAIN_SHA = '091ec0cc4610cdcc061d90d5e816e4de31111988b66d01bc0e3e21f4ba3a10c6'
VAL_SHA = '0c2139d34d23c79f4ba95cef71052e0a715ee4f5d57afa69df458c29d7916731'
INITIALIZERS = {
    'sft': ('initializers/accepted288/adapter', {
        'adapter_model.safetensors': '2765f6b64a513f66a26e070a0d44af84efd387d7cf06637f27464a6b6ffd7b1f',
        'adapter_config.json': '24d73f4d441572112012e19447d1799244cdeec1bb27d5a54da0d11976aadf55'}),
    'grpo': ('initializers/privileged_sft/checkpoint-56', {
        'adapter_model.safetensors': 'a2aebf3615d446ec56f2e68b878ebc11fd374ee6285ae0b62cb684c23cb92afd',
        'adapter_config.json': '416b67b37aace46cfb2501eece5fbf0cf98fb69d858dba7ccf16bda11b314ea5',
        'experiment_metadata.json': '71152c87971716855afc02df7f034d247fd33bfa7c1a185fce43cda372cb7c2e'})}
SFT_MANIFEST_SHA = 'b1c84c3a9deb5293540263ecf725b0f48f4cda04b8002e60f1e410436b2a5789'
GRPO_SCOPE_SHA = 'dbbaf674a6f075c4dceb39c84c7ff714e9069ec640c6fd7e5a4cc1d9e005a060'
ORIGINAL_GRPO_SHA = '82c8cb8f645c06ce4f7db467045151ed66ebc60a2787ac76b22ab1dee1b6ef4b'


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_bundle(repo):
    repo = Path(repo).resolve()
    lock = read(repo / 'REPLAY_INPUT_SHA256.json')
    need(lock['schema'] == 1 and lock['purpose'] == 'portable replay input/source identity', 'Wrong replay input lock')
    need(isinstance(lock['files_sha256'], dict) and lock['files_sha256'], 'Empty replay source/input map')
    for name, expected in lock['files_sha256'].items():
        path = (repo / name).resolve()
        need(path.is_relative_to(repo) and sha(path) == expected, 'Bundled input/source changed: ' + name)
    need(sha(repo / 'training/round17/project/train_optimizer_grpo.py') == ORIGINAL_GRPO_SHA,
         'Original historical GRPO source changed')
    need(sha(repo / 'initializers/privileged_sft/manifest.json') == SFT_MANIFEST_SHA, 'Original SFT manifest changed')
    for folder, values in INITIALIZERS.values():
        for name, expected in values.items():
            need(sha(repo / folder / name) == expected, 'Fixed own initializer changed: ' + name)
    return sha(repo / 'REPLAY_INPUT_SHA256.json')


def load_guard(repo):
    path = Path(repo) / 'project/snapshot_guard.py'
    spec = importlib.util.spec_from_file_location('portable_verified_snapshot', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_inputs(repo, stage, model, data_dir):
    need(stage in INITIALIZERS, 'Unknown replay stage')
    bundle_sha = verify_bundle(repo)
    model, data_dir = Path(model).resolve(), Path(data_dir).resolve()
    need(model.is_dir(), 'Provide a local pinned Qwen snapshot directory')
    verified = Path(load_guard(repo).resolve_verified_model(str(model), local_files_only=True)).resolve()
    need(verified == model, 'Model resolution changed the requested local directory')
    train = data_dir / 'train.csv'
    need(sha(train) == TRAIN_SHA, 'Use the unchanged official 1800-row train.csv')
    with train.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    need(len(rows) == len({r['id'] for r in rows}) == 1800 and all(r['id'].startswith('train_') for r in rows),
         'Official train row identity/count differs')
    return {'bundle_lock_sha256': bundle_sha, 'train_sha256': TRAIN_SHA,
            'model_directory': str(model), 'data_directory': str(data_dir),
            'initializer': str((Path(repo) / INITIALIZERS[stage][0]).resolve()),
            'base_snapshot_manifest_sha256': sha(Path(repo) / 'project/base_snapshot_manifest.json'),
            'validation_or_test_used_for_optimization': False}


def grpo_spec(repo):
    repo = Path(repo).resolve()
    return {'schema': 1, 'phase': 'optimizer_grpo', 'arm': 'adam_small', 'optimizer': 'adamw',
            'adam_reference_lr': 1e-6, 'prompt': 'short_eq', 'scope_sha256': GRPO_SCOPE_SHA,
            'expected_parameters': 998400, 'expected_trainable_tensors': 288,
            'initializer_sha256': {k: v for k, v in INITIALIZERS['grpo'][1].items() if k != 'experiment_metadata.json'},
            'sft_lineage': {'manifest_path': str(repo / 'initializers/privileged_sft/manifest.json'),
                            'manifest_sha256': SFT_MANIFEST_SHA,
                            'checkpoint_metadata_sha256': INITIALIZERS['grpo'][1]['experiment_metadata.json'],
                            'selected_step': 56}}


def verify_execution_plan(repo, plan_path):
    """Replacement for only the original 622-file historical activation gate."""
    repo, plan_path = Path(repo).resolve(), Path(plan_path).resolve()
    plan = read(plan_path)
    need(plan['schema'] == 1 and plan['stage'] == 'grpo' and plan['execution_requested'] is True,
         'An explicit portable GRPO execution plan is required')
    need(Path(plan['repo']).resolve() == repo and plan['original_history_audit_reexecuted'] is False,
         'Wrong replay root or misleading historical audit claim')
    parser = argparse.ArgumentParser(add_help=False)
    for key in ('model', 'train', 'output', 'init-adapter', 'adapter-spec', 'arm'):
        parser.add_argument('--' + key, required=True)
    actual, _ = parser.parse_known_args(sys.argv[1:])
    need(actual.arm == 'adam_small', 'This replay is the selected fresh-AdamW arm only')
    expected = {'model': plan['model_directory'], 'train': str(Path(plan['data_directory']) / 'train.csv'),
                'output': plan['training_output'], 'init_adapter': str(repo / INITIALIZERS['grpo'][0]),
                'adapter_spec': plan['adapter_spec_path']}
    need(all(Path(getattr(actual, key)).resolve() == Path(value).resolve() for key, value in expected.items()),
         'Actual training arguments differ from the portable execution plan')
    current = verify_inputs(repo, 'grpo', plan['model_directory'], plan['data_directory'])
    need(current == plan['verified_inputs'], 'Portable replay inputs changed after preflight')
    need(sha(plan['adapter_spec_path']) == plan['adapter_spec_sha256']
         and read(plan['adapter_spec_path']) == grpo_spec(repo), 'Relocated specification changed')
    need(sha(repo / 'scripts/reproduce_training.py') == plan['runner_sha256'], 'Replay runner changed')
    need(sha(repo / 'training/portable_grpo/project/train_optimizer_grpo.py') == plan['portable_trainer_sha256'],
         'Portable trainer changed')
    need(not Path(plan['training_output']).exists(), 'Training output already exists; no resume or overwrite')
    return {'gate_kind': 'explicit_portable_replay_input_contract',
            'original_622_file_history_gate_reexecuted': False,
            'original_trainer_sha256': ORIGINAL_GRPO_SHA,
            'portable_trainer_sha256': plan['portable_trainer_sha256'],
            'portable_runner_sha256': plan['runner_sha256'],
            'portable_contract_sha256': sha(__file__), 'replay_plan_sha256': sha(plan_path),
            'bundle_lock_sha256': current['bundle_lock_sha256'],
            'prior_validation_or_test_records_used_for_optimization': False}
