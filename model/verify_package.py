"""Prepare/verify a portable R18 candidate archive. Never runs prediction or training.

Build is explicit and requires the completed300-step GRPO pipeline, all six
official validation outputs, and its recorded selection. Original provenance
is retained; only prompt source paths and the runtime prompt-hash binding are
translated. The selected adapter's weight/config bytes are never changed.
"""
from pathlib import Path, PureWindowsPath
import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import zipfile

TRAIN_SHA = '091ec0cc4610cdcc061d90d5e816e4de31111988b66d01bc0e3e21f4ba3a10c6'
VAL_SHA = '0c2139d34d23c79f4ba95cef71052e0a715ee4f5d57afa69df458c29d7916731'
TEST_SHA = 'f2ecb6f6767e261ddc1e568c4621814af67b9ae1ed87b235e5419ad798da5896'
REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
ROOT_NAME = 'Project2_Round18_GRPO'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def copy_file(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    need(sha(source) == sha(destination), 'Copy changed bytes: ' + str(source))


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def messages(prompt, expression):
    result = [{'role': 'system', 'content': prompt['system']}]
    for shot in prompt['shots']:
        result.extend([{'role': 'user', 'content': 'Calculate ' + shot['expression']},
                       {'role': 'assistant', 'content': shot.get('prompt_text', shot['native_text'])}])
    return result + [{'role': 'user', 'content': 'Calculate ' + expression}]


def translated_prompt(original, mapping):
    local = copy.deepcopy(original)
    for shot in local['shots']:
        shot['source_file'] = mapping[shot['source_file_sha256']]
    return local


def verify_translation(original, local):
    need(len(original['shots']) == len(local['shots']) == 6, 'Exactly six fixed examples required')
    restored = copy.deepcopy(local)
    for old, new in zip(original['shots'], restored['shots']):
        path = Path(new['source_file'])
        windows = PureWindowsPath(new['source_file'])
        need(not path.is_absolute() and not windows.drive and not windows.root
             and '..' not in path.parts and '..' not in windows.parts, 'Portable source path escapes package')
        new['source_file'] = old['source_file']
    need(restored == original, 'Prompt translation changed more than source_file paths')
    need(messages(original, '{query}') == messages(local, '{query}'), 'Prompt messages changed')


def runtime_metadata(original, original_prompt_sha, local_prompt_sha):
    need(original['stage'] == 'grpo' and original['prompt_sha256'] == original_prompt_sha,
         'Original checkpoint metadata does not bind original prompt')
    result = copy.deepcopy(original)
    result['prompt_sha256'] = local_prompt_sha
    return result


def load_project(project):
    """Source files are checked by the caller before this local import."""
    sys.path.insert(0, str(project))
    spec = importlib.util.spec_from_file_location('candidate_pipeline_contract', project / 'pipeline_common.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def input_token_receipt(project, original, local, local_prompt_path, model, data_dir):
    common = load_project(project)
    tok = common.load_tokenizer(model)  # CPU tokenizer only, never load_model.
    for name, expected in [('train.csv', TRAIN_SHA), ('validation.csv', VAL_SHA), ('test.csv', TEST_SHA)]:
        need(sha(data_dir / name) == expected, 'Official input bytes changed: ' + name)
    train = csv_rows(data_dir / 'train.csv')
    train_for_check = [dict(r, answer=int(r['answer'])) for r in train]
    common.load_prompt(local_prompt_path, tok, train_for_check)
    result = {}
    for name, expected, count in [('train.csv', TRAIN_SHA, 1800), ('validation.csv', VAL_SHA, 300), ('test.csv', TEST_SHA, 600)]:
        need(sha(data_dir / name) == expected, 'Official input bytes changed: ' + name)
        rows = csv_rows(data_dir / name)
        need(len(rows) == len({r['id'] for r in rows}) == count, 'Input count/IDs differ')
        stream = hashlib.sha256()
        lengths = []
        for row in rows:
            old_messages, new_messages = messages(original, row['expression']), common.messages(local, row['expression'])
            need(old_messages == new_messages, 'Semantic messages changed for ' + row['id'])
            a = tok.apply_chat_template(old_messages, tokenize=True, add_generation_prompt=True)
            b = tok.apply_chat_template(new_messages, tokenize=True, add_generation_prompt=True)
            need(a == b and len(a) <= 512, 'Prompt token IDs changed/truncated for ' + row['id'])
            stream.update(json.dumps([row['id'], a], separators=(',', ':')).encode())
            lengths.append(len(a))
        result[name] = {'data_sha256': expected, 'rows': count, 'all_messages_and_token_IDs_identical': True,
                        'ordered_ID_and_prompt_token_digest': stream.hexdigest(),
                        'min_prompt_tokens': min(lengths), 'max_prompt_tokens': max(lengths)}
    return {'tokenizer_only': True, 'model_forward': False, 'test_output_evaluated': False,
            'all_official_inputs': result}


def verify_completed_candidate(round_root, checkpoint, data_dir):
    need(checkpoint.name in {f'checkpoint-{s}' for s in range(50, 301, 50)}, 'Only declared GRPO checkpoints are eligible')
    plan = read(round_root / 'pipeline_plan.json')
    progress = read(round_root / 'pipeline_progress.json')
    selection = read(round_root / 'selection.json')
    need(progress['status'] == selection['status'] == 'completed', 'Pipeline/selection is not completed')
    need(len(progress['completed']) == 18 and all(x['status'] == 'completed' for x in progress['completed']),
         'All18 completed stages are required')
    need(progress['selection_sha256'] == sha(round_root / 'selection.json'), 'Selection receipt changed')
    need(sha(round_root / 'prompt.json') == plan['prompt_sha256'], 'Original fixed prompt changed')
    for name, value in plan['source_sha256'].items():
        need(sha(round_root / 'project' / name) == value, 'Frozen project source changed: ' + name)
    selected = selection['selected']
    need(Path(selected['adapter']).resolve() == checkpoint.resolve(), 'Explicit checkpoint is not the recorded selection')
    run = checkpoint.parent
    runs = run.parent
    stage_paths = {'base_validation': runs / 'base_validation/inference_manifest.json',
                   'distill_weights': runs / 'distill_weights/manifest.json', 'grpo': run / 'manifest.json'}
    for i in range(1, 4):
        stage_paths.update({f'distill_r{i}': runs / f'distill_r{i}/manifest.json',
                            f'sft_r{i}': runs / f'sft_r{i}/manifest.json',
                            f'sft_r{i}_validation': runs / f'sft_r{i}/validation/inference_manifest.json'})
    stage_paths.update({f'grpo_validation_{i}': run / f'validation-{i}/inference_manifest.json' for i in range(50, 301, 50)})
    need({x['name'] for x in progress['completed']} == set(stage_paths), 'Completed stage names differ')
    for stage in progress['completed']:
        path = stage_paths[stage['name']]
        need(sha(path) == stage['manifest_sha256'] and read(path)['status'] == 'completed',
             'Completed stage receipt changed: ' + stage['name'])
    manifest = read(run / 'manifest.json')
    need(manifest['status'] == 'completed' and manifest['stage'] == 'grpo'
         and manifest['completed_steps'] == 300 and manifest['train_sha256'] == TRAIN_SHA,
         'Only completed GRPO300 from official train is eligible')
    need(manifest['prompt_sha256'] == plan['prompt_sha256'], 'GRPO prompt identity differs')
    for name, value in manifest['source_sha256'].items():
        need(sha(round_root / 'project' / name) == value, 'Executed GRPO source changed')
    for name, value in manifest['evidence_sha256'].items():
        need(sha(run / name) == value, 'Executed GRPO evidence changed: ' + name)
    for name, value in selected['adapter_files_sha256'].items():
        need(sha(checkpoint / name) == value, 'Selected adapter bytes changed')
    need(sha(data_dir / 'validation.csv') == VAL_SHA, 'Official validation bytes required')
    validation_rows = csv_rows(data_dir / 'validation.csv')
    common = load_project(round_root / 'project')
    from official.reward import parse_answer, INVALID
    results = []
    for step in range(50, 301, 50):
        folder = run / f'validation-{step}'
        vm = read(folder / 'inference_manifest.json')
        need(vm['status'] == 'completed' and vm['count'] == 300 and vm['data_sha256'] == VAL_SHA
             and vm['prompt_sha256'] == plan['prompt_sha256'], 'Incomplete/mismatched full validation')
        for name, value in vm['source_sha256'].items():
            need(sha(round_root / 'project' / name) == value, 'Validation source changed')
        for name, value in vm['evidence_sha256'].items():
            need(sha(folder / name) == value, 'Validation evidence changed')
        cp = run / f'checkpoint-{step}'
        need(vm['adapter_files_sha256'] == common.adapter_files(cp), 'Validation checkpoint differs')
        predictions = [json.loads(x) for x in (folder / 'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
        need(len(predictions) == len(validation_rows) == 300, 'Full validation row count required')
        correct = hard = invalid = 0
        for row, pred in zip(validation_rows, predictions):
            need(row['id'] == pred['id'] and row['expression'] == pred['expression'], 'Validation source/order differs')
            answer = parse_answer(pred['generated_text'])
            good = answer != INVALID and answer == int(row['answer'])
            need(pred['parsed_answer'] == answer and pred['correct'] == good
                 and pred['valid_format'] == (answer != INVALID), 'Cached/native parser mismatch')
            correct += good
            hard += good and row['difficulty'] == 'hard'
            invalid += answer == INVALID
        metrics = read(folder / 'metrics.json')
        need(metrics['correct'] == correct and metrics['invalid'] == invalid, 'Validation metric differs')
        results.append({'step': step, 'correct': correct, 'hard': hard, 'invalid': invalid})
    best = max(results, key=lambda x: (x['correct'], x['hard'], -x['invalid'], -x['step']))
    need(all(selected[k] == best[k] for k in best), 'Recorded selection differs from independent full validation recount')
    metadata = read(checkpoint / 'experiment_metadata.json')
    need(metadata['step'] == best['step'] and metadata['adapter_files_sha256'] == selected['adapter_files_sha256'],
         'Checkpoint metadata differs')
    need(metadata['source_sha256'] == manifest['source_sha256'] and metadata['plan_sha256'] == manifest['plan_sha256'],
         'Checkpoint source/plan binding differs')
    for name, field in [('optimizer.pt', 'optimizer_sha256'), ('scheduler.pt', 'scheduler_sha256')]:
        need(sha(checkpoint / name) == metadata[field], 'Original omitted optimizer/scheduler state changed')
    return {'selected': selected, 'validation_recount': results,
            'source_manifest_sha256': sha(run / 'manifest.json'), 'source_selection_sha256': sha(round_root / 'selection.json'),
            'source_pipeline_progress_sha256': sha(round_root / 'pipeline_progress.json')}


def verify_package(folder, model=None, data_dir=None):
    folder = Path(folder).resolve()
    inventory = read(folder / 'FILE_SHA256.json')
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file() and p.relative_to(folder).as_posix() != 'FILE_SHA256.json'
              and '__pycache__' not in p.parts}
    need(actual == set(inventory['files_sha256']), 'Package member set changed')
    for name, value in inventory['files_sha256'].items():
        path = (folder / name).resolve()
        need(path.is_relative_to(folder) and sha(path) == value, 'Package file changed: ' + name)
    original = read(folder / 'provenance/prompt_original.json')
    local = read(folder / 'prompt_local.json')
    verify_translation(original, local)
    translation = read(folder / 'translation_receipt.json')
    old_meta = read(folder / 'provenance/checkpoint_metadata_original.json')
    checkpoint = (folder / translation['runtime_checkpoint']).resolve()
    need(checkpoint.is_relative_to(folder) and checkpoint.name == f"checkpoint-{old_meta['step']}", 'Runtime checkpoint path differs')
    new_meta = read(checkpoint / 'experiment_metadata.json')
    need(new_meta == runtime_metadata(old_meta, sha(folder / 'provenance/prompt_original.json'),
                                     sha(folder / 'prompt_local.json')), 'Runtime metadata changed beyond declared prompt hash')
    need(translation['original_prompt_sha256'] == sha(folder / 'provenance/prompt_original.json')
         and translation['portable_prompt_sha256'] == sha(folder / 'prompt_local.json'), 'Translation prompt hashes differ')
    need(translation['original_checkpoint_metadata_sha256'] == sha(folder / 'provenance/checkpoint_metadata_original.json')
         and translation['runtime_checkpoint_metadata_sha256'] == sha(checkpoint / 'experiment_metadata.json'), 'Translation metadata hashes differ')
    for name, value in old_meta['adapter_files_sha256'].items():
        need(sha(checkpoint / name) == value, 'Adapter bytes differ from original checkpoint metadata')
    for name, value in read(folder / 'provenance/pipeline_plan.json')['source_sha256'].items():
        need(sha(folder / 'project' / name) == value, 'Packaged project differs from original execution plan')
    for shot in local['shots']:
        path = (folder / shot['source_file']).resolve()
        need(path.is_relative_to(folder) and sha(path) == shot['source_file_sha256'], 'Original full demo source bytes changed')
    if model is not None or data_dir is not None:
        need(model is not None and data_dir is not None, 'Supply both --model and --data-dir for tokenizer-only verification')
        current = input_token_receipt(folder / 'project', original, local, folder / 'prompt_local.json', model, data_dir)
        need(current == translation['tokenization_equivalence'], 'Portable official prompt token receipt changed')
    return {'status': 'completed', 'passed': True, 'file_count': len(actual),
            'tokenizer_verification_repeated': model is not None, 'model_forward': False, 'submission_generated': False}


def build(round_root, checkpoint, model, data_dir, output):
    need(not output.exists() and not output.with_suffix('.package_receipt.json').exists()
         and output.suffix.lower() == '.zip', 'Choose a new ZIP and receipt path')
    ready = verify_completed_candidate(round_root, checkpoint, data_dir)
    prompt_path = round_root / 'prompt.json'
    original = read(prompt_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='r18-candidate-build-', dir=output.parent) as temporary:
        folder = Path(temporary) / ROOT_NAME
        folder.mkdir()
        for source in (round_root / 'project').rglob('*'):
            if source.is_file() and '__pycache__' not in source.parts:
                copy_file(source, folder / 'project' / source.relative_to(round_root / 'project'))
        copy_file(round_root / 'run_pipeline.py', folder / 'run_pipeline.py')
        copy_file(Path(__file__), folder / 'verify_package.py')
        copy_file(prompt_path, folder / 'provenance/prompt_original.json')
        mapping = {}
        for shot in original['shots']:
            source = Path(shot['source_file'])
            if not source.is_absolute():
                source = prompt_path.parent / source
            need(sha(source) == shot['source_file_sha256'], 'Original native demo evidence changed')
            name = 'evidence/demo_source_' + shot['source_file_sha256'] + '.jsonl'
            if shot['source_file_sha256'] not in mapping:
                copy_file(source, folder / name)
                mapping[shot['source_file_sha256']] = name
        local = translated_prompt(original, mapping)
        verify_translation(original, local)
        write(folder / 'prompt_local.json', local)
        metadata = read(checkpoint / 'experiment_metadata.json')
        runtime = Path('checkpoints') / checkpoint.name
        copy_file(checkpoint / 'experiment_metadata.json', folder / 'provenance/checkpoint_metadata_original.json')
        for name in ['adapter_model.safetensors', 'adapter_config.json']:
            copy_file(checkpoint / name, folder / runtime / name)
        write(folder / runtime / 'experiment_metadata.json', runtime_metadata(metadata, sha(prompt_path), sha(folder / 'prompt_local.json')))
        for name in ['pipeline_plan.json', 'pipeline_progress.json', 'selection.json', 'reference_review.json',
                     'collection_source_review.json', 'grpo_source_review.json', 'grpo_runtime_review.json',
                     'pipeline_source_review.json', 'sft_source_review.json', 'sft_prompt_and_micro8_addendum.json',
                     'sft_metadata_serialization_review.json', 'pipeline_plan_failed_metadata.json', 'pipeline_progress_failed_metadata.json',
                     'existing_baseline_inventory.json']:
            if (round_root / name).is_file():
                copy_file(round_root / name, folder / 'provenance' / name)
        for source in (round_root / 'reference').iterdir():
            if source.is_file():
                copy_file(source, folder / 'reference' / source.name)
        for stage in ['distill_r1', 'sft_r1', 'distill_r2', 'sft_r2', 'distill_r3', 'sft_r3', 'distill_weights', 'grpo', 'sft_r1_failed_metadata']:
            source = checkpoint.parent.parent / stage
            for name in ['manifest.json', 'plan.json', 'training_log.jsonl']:
                if (source / name).is_file():
                    copy_file(source / name, folder / 'provenance/stages' / stage / name)
        for step in range(50, 301, 50):
            source = checkpoint.parent / f'validation-{step}'
            for name in ['inference_manifest.json', 'metrics.json', 'predictions.jsonl']:
                copy_file(source / name, folder / 'provenance/validations' / str(step) / name)
        token_receipt = input_token_receipt(folder / 'project', original, local, folder / 'prompt_local.json', model, data_dir)
        translation = {'schema': 1, 'status': 'completed', 'passed': True,
            'purpose': 'Explicit path-derived runtime metadata, not an original training receipt',
            'original_prompt_sha256': sha(prompt_path), 'portable_prompt_sha256': sha(folder / 'prompt_local.json'),
            'original_checkpoint_metadata_sha256': sha(checkpoint / 'experiment_metadata.json'),
            'runtime_checkpoint_metadata_sha256': sha(folder / runtime / 'experiment_metadata.json'),
            'runtime_checkpoint': runtime.as_posix(), 'only_prompt_fields_changed': ['shots[*].source_file'],
            'only_checkpoint_metadata_fields_changed': ['prompt_sha256'], 'full_native_source_files': mapping,
            'weights_and_config_byte_identical': True, 'project_inference_source_byte_identical': True,
            'tokenization_equivalence': token_receipt, 'candidate_evidence': ready,
            'no_training_or_prediction_run_by_packager': True, 'no_test_CSV_included_or_generated': True,
            'omitted_checkpoint_state_sha256': {p.name: sha(p) for p in checkpoint.iterdir()
                                               if p.is_file() and p.name not in ['adapter_model.safetensors', 'adapter_config.json', 'experiment_metadata.json']}}
        write(folder / 'translation_receipt.json', translation)
        readme = f'''# R18 selected GRPO candidate\n\nThis archive was built only after completed GRPO300, six full300 validation runs, and recorded selection. Selected checkpoint: {checkpoint.name}. Original weights/config and project source bytes are unchanged. No submission CSV is included or generated by this packager.\n\n## Verify on CPU\n\n`python verify_package.py --verify .`\n\nThis checks all archive-member hashes and the explicit relocation. To additionally recheck all2700 original input prompt token IDs without a model forward: `python verify_package.py --verify . --model /path/to/local/base --data-dir /path/to/official-data`.\n\n## Local pinned base model\n\nUse Qwen/Qwen2.5-0.5B-Instruct revision `{REVISION}`. For example, download it explicitly with `hf download Qwen/Qwen2.5-0.5B-Instruct --revision {REVISION} --local-dir /path/to/local/base`. The unchanged snapshot guard validates all required model/tokenizer file hashes before use. Official CSVs and base-model weights are not bundled. Use the dependency versions recorded in provenance/stages/grpo/manifest.json.\n\n## Optional validation inference\n\n`python project/infer_fixed.py --model /path/to/local/base --prompt prompt_local.json --adapter {runtime.as_posix()} --data /path/to/official-data/validation.csv --output /path/to/new-validation`\n\nOnly if test inference is explicitly wanted, use the same command with `--data /path/to/official-data/test.csv --allow-test --output /path/to/new-test`. That creates predictions.csv; it was not invoked by packaging. No prediction repair, voting or expression solver is used.\n\n## R18 training replay\n\n`python run_pipeline.py --model /path/to/local/base --train /path/to/official-data/train.csv --validation /path/to/official-data/validation.csv --prompt prompt_local.json --runs /path/to/new-runs --micro-batch 8`\n\nThis prints the serial plan; add `--execute` to launch real GPU work. All three SFT rounds start fresh from the prescribed base and use cumulative own sampled training traces; only completed GRPO checkpoints are eligible. This relocated replay has not been GPU rerun during packaging. It reuses the six fixed own-project native examples supplied as evidence, rather than regenerating their earlier R8 ancestry. Training raw logs/optimizer states not needed for inference are retained in the separate experiment workspace, not claimed to be reproduced by this compact archive.\n\n## Explicit relocation and attribution\n\n`provenance/prompt_original.json` and `provenance/checkpoint_metadata_original.json` retain their original bytes and old absolute provenance paths. `prompt_local.json` changes only the six source_file paths to the bundled full native source file. The runtime checkpoint metadata changes only prompt_sha256 so the unchanged inference program can validate the relocated prompt. These runtime metadata are derived path bindings, not rewritten original training evidence. The translation receipt verifies all messages and all official input token IDs are unchanged.\n\nMethod source: https://github.com/adhyayanverma/grpo-arithmetic-lora/tree/d759a3d99a7a93ccb38744dfc92651515af0e5f1 . Original source files and hashes are included in reference/. This is an adaptation using our own permitted-model demonstrations and new training, not the external adapter, predictions or CSV data. Fixed demonstration formatting copies existing native spans; no intermediate arithmetic truth is asserted.\n'''
        (folder / 'README.md').write_text(readme, encoding='utf-8')
        inventory = {p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts}
        write(folder / 'FILE_SHA256.json', {'schema': 1, 'files_sha256': inventory,
                                         'note': 'Byte identity inventory; not a cryptographic signature.'})
        verify_package(folder)
        with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name in sorted([*inventory, 'FILE_SHA256.json']):
                archive.write(folder / name, ROOT_NAME + '/' + name)
        with zipfile.ZipFile(output) as archive:
            expected = {ROOT_NAME + '/' + k: v for k, v in inventory.items()}
            expected[ROOT_NAME + '/FILE_SHA256.json'] = sha(folder / 'FILE_SHA256.json')
            need(len(archive.namelist()) == len(expected) and set(archive.namelist()) == set(expected), 'ZIP member set mismatch')
            for name, value in expected.items():
                need(hashlib.sha256(archive.read(name)).hexdigest() == value, 'ZIP member bytes changed')
        result = {'status': 'completed', 'passed': True, 'zip_sha256': sha(output), 'zip_members': len(expected),
                  'zip_bytes': output.stat().st_size, 'all_members_verified': True, 'selected_checkpoint': checkpoint.name,
                  'translation_receipt_sha256': sha(folder / 'translation_receipt.json'),
                  'no_GPU_or_new_prediction': True, 'no_submission_CSV': True}
        write(output.with_suffix('.package_receipt.json'), result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', type=Path, help='Verify an already extracted package on CPU')
    parser.add_argument('--round-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--build', action='store_true', help='Explicitly build only after all completion/selection gates pass')
    args = parser.parse_args()
    if args.verify:
        result = verify_package(args.verify, args.model, args.data_dir)
    else:
        need(args.checkpoint is not None and args.data_dir is not None, 'Supply an explicit --checkpoint and --data-dir; no candidate is chosen by this tool')
        if args.build:
            need(args.model is not None and args.output is not None, '--build requires local --model and new --output ZIP')
            result = build(args.round_root.resolve(), args.checkpoint.resolve(), args.model.resolve(), args.data_dir.resolve(), args.output.resolve())
        else:
            result = verify_completed_candidate(args.round_root.resolve(), args.checkpoint.resolve(), args.data_dir.resolve())
            result.update(status='completed_candidate_preflight_only', GPU_used=False)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
