"""Portable replay: CPU dry-run by default; explicit --execute trains and validates.

No test.csv, sample submission, hidden score, or submission generation is used.
This new replay wrapper was CPU-tested, not GPU-retrained for the upload package.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time

from replay_contract import (TRAIN_SHA, VAL_SHA, INITIALIZERS, verify_inputs,
                             verify_bundle, grpo_spec, read, sha, need)

REPO = Path(__file__).resolve().parents[1]


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def command(stage, model, data, run, spec):
    if stage == 'sft':
        return [sys.executable, '-u', str(REPO / 'training/round13/project/train_privileged_sft.py'),
                '--model', str(model), '--train', str(data / 'train.csv'),
                '--init-adapter', str(REPO / INITIALIZERS['sft'][0]), '--output', str(run)]
    return [sys.executable, '-u', str(REPO / 'training/portable_grpo/project/train_optimizer_grpo.py'),
            '--model', str(model), '--train', str(data / 'train.csv'),
            '--init-adapter', str(REPO / INITIALIZERS['grpo'][0]), '--output', str(run),
            '--adapter-spec', str(spec), '--arm', 'adam_small', '--lr', '1e-6', '--steps', '64',
            '--save-steps', '16', '--seed', '2102', '--beta', '0.02', '--group-size', '8',
            '--temperature', '1.2', '--num-iterations', '1']


def run_child(label, arguments, output, environment):
    log = output / (label + '.log')
    start = time.monotonic()
    with log.open('x', encoding='utf-8') as stream:
        result = subprocess.run(arguments, cwd=REPO, env=environment, stdout=stream,
                                stderr=subprocess.STDOUT, check=False)
    receipt = {'command': arguments, 'exit_code': result.returncode,
               'elapsed_seconds': time.monotonic() - start, 'log_sha256': sha(log)}
    write(output / (label + '.process.json'), receipt)
    need(result.returncode == 0, label + ' failed; preserve this output and use no automatic retry')
    return receipt


def measure_validation(folder, data):
    """Reparse saved native text against provided labels; never evaluate expressions."""
    import csv
    need(sha(data / 'validation.csv') == VAL_SHA, 'Validation split changed')
    with (data / 'validation.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    predictions = [json.loads(line) for line in (folder / 'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    need(len(rows) == len(predictions) == 300, 'Validation must cover all300 official rows')
    spec = importlib.util.spec_from_file_location('replay_official_parser', REPO / 'project/official/reward.py')
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    correct = invalid = 0
    strata = {}
    for row, prediction in zip(rows, predictions):
        need(row['id'] == prediction['id'] and row['expression'] == prediction['expression'], 'Validation row/order changed')
        answer = parser.parse_answer(prediction['generated_text'])
        good = answer != parser.INVALID and answer == int(row['answer'])
        need(prediction['parsed_answer'] == answer and prediction['correct'] == good
             and prediction['valid_format'] == (answer != parser.INVALID), 'Native parser/cache differs')
        correct += good
        invalid += answer == parser.INVALID
        strata[row['difficulty']] = strata.get(row['difficulty'], 0) + good
    metrics = read(folder / 'metrics.json')
    need(metrics['count'] == 300 and metrics['correct'] == correct, 'Cached validation metric differs')
    return {'count': 300, 'correct': correct, 'invalid': invalid, 'by_difficulty_correct': strata,
            'files_sha256': {n: sha(folder / n) for n in ('predictions.jsonl', 'metrics.json', 'inference_manifest.json')}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['sft', 'grpo'], default='grpo')
    parser.add_argument('--model', type=Path, required=True, help='Local pinned Qwen2.5-0.5B-Instruct snapshot')
    parser.add_argument('--data-dir', type=Path, required=True, help='Directory with original official train.csv and validation.csv')
    parser.add_argument('--output', type=Path, required=True, help='New replay directory; never overwrite an existing directory')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true', help='Explicitly permit real GPU training followed by validation only')
    mode.add_argument('--dry-run', action='store_true', help='CPU verification only (the default)')
    args = parser.parse_args(argv)
    args.model, args.data_dir, args.output = args.model.resolve(), args.data_dir.resolve(), args.output.resolve()
    need(not args.output.exists(), 'Output already exists; no resume or overwrite')
    need(not any(args.output.is_relative_to(REPO / x) for x in ('project', 'training', 'scripts', 'initializers', 'provenance')),
         'Use a new output outside immutable source/input folders')
    verified = verify_inputs(REPO, args.stage, args.model, args.data_dir)
    environment = os.environ.copy()
    environment.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if not args.execute:
        # Temporary specification is removed afterward. The requested output remains absent.
        with tempfile.TemporaryDirectory(prefix='project2-cpu-preflight-') as directory:
            spec = Path(directory) / 'adapter_spec.json'
            write(spec, grpo_spec(REPO))
            arguments = command(args.stage, args.model, args.data_dir, args.output / 'run', spec) + ['--dry-run']
            result = subprocess.run(arguments, cwd=REPO, env=environment, capture_output=True, text=True,
                                    encoding='utf-8', check=False)
            need(result.returncode == 0, 'Inner CPU dry-run failed: ' + result.stderr[-3000:])
        need(not args.output.exists(), 'Dry-run unexpectedly created requested output')
        print(json.dumps({'status': 'cpu_preflight_passed', 'stage': args.stage, 'verified_inputs': verified,
                          'runner_sha256': sha(__file__), 'gpu_used': False, 'base_model_loaded': False,
                          'training_or_inference_executed': False, 'output_created': False,
                          'original_history_audit_reexecuted': False,
                          'scope': 'Exact bundled checkpoint and mathematical recipe; new explicit portable provenance gate.',
                          'next': 'Add --execute to this same command for GPU training and validation; no test generation.'}, indent=2))
        return
    need(sha(args.data_dir / 'validation.csv') == VAL_SHA, 'Provide unchanged official validation.csv')
    args.output.mkdir(parents=True, exist_ok=False)
    spec_path = args.output / 'adapter_spec.json'
    write(spec_path, grpo_spec(REPO))
    train_output = args.output / 'run'
    plan = {'schema': 1, 'stage': args.stage, 'execution_requested': True, 'repo': str(REPO),
            'original_history_audit_reexecuted': False, 'verified_inputs': verified,
            'model_directory': str(args.model), 'data_directory': str(args.data_dir),
            'training_output': str(train_output), 'adapter_spec_path': str(spec_path),
            'adapter_spec_sha256': sha(spec_path), 'runner_sha256': sha(__file__),
            'portable_trainer_sha256': sha(REPO / 'training/portable_grpo/project/train_optimizer_grpo.py'),
            'historical_selected_GRPO_checkpoint': 16, 'historical_selected_validation_correct': 291,
            'historical_score_is_not_a_guarantee_for_this_replay': True,
            'test_generation': False}
    plan_path = args.output / 'execution_plan.json'
    write(plan_path, plan)
    environment['PROJECT2_PORTABLE_REPLAY_PLAN'] = str(plan_path)
    receipt = {'status': 'running', 'stage': args.stage, 'execution_plan_sha256': sha(plan_path),
               'processes': [], 'test_generation': False}
    write(args.output / 'replay_receipt.json', receipt)
    try:
        receipt['processes'].append(run_child('train', command(args.stage, args.model, args.data_dir, train_output, spec_path), args.output, environment))
        manifest = read(train_output / 'manifest.json')
        expected_steps = 113 if args.stage == 'sft' else 64
        need(manifest['status'] == 'completed' and manifest['completed_steps'] == expected_steps
             and manifest['train_sha256'] == TRAIN_SHA, 'Actual training did not complete the required recipe')
        need(verify_bundle(REPO) == verified['bundle_lock_sha256'], 'Replay source/input bytes changed during training')
        steps = (28, 56, 113) if args.stage == 'sft' else (16, 32, 64)
        results = []
        for step in steps:
            adapter = train_output / ('checkpoint-' + str(step))
            folder = args.output / ('validation-' + str(step))
            arguments = [sys.executable, '-u', str(REPO / 'project/infer.py'), '--model', str(args.model),
                         '--adapter', str(adapter), '--data', str(args.data_dir / 'validation.csv'),
                         '--output', str(folder), '--evaluate', '--batch-size', '8', '--max-new-tokens', '128',
                         '--repetition-penalty', '1.0', '--prompt', 'short_eq', '--seed', '42', '--threads', '8']
            receipt['processes'].append(run_child('validation-' + str(step), arguments, args.output, environment))
            results.append({'step': step, **measure_validation(folder, args.data_dir),
                            'adapter_sha256': {n: sha(adapter / n) for n in ('adapter_model.safetensors', 'adapter_config.json')}})
        best = min(results, key=lambda x: (-x['correct'], -x['by_difficulty_correct']['hard'], x['invalid'], x['step']))
        receipt.update(status='completed', optimizer_updates=expected_steps, actual_validations=results,
                       selected_by_actual_replay_results=best, original_history_audit_reexecuted=False,
                       source_inputs_unchanged=verify_bundle(REPO) == verified['bundle_lock_sha256'],
                       no_submission_created=True, native_INVALIDs_preserved=True)
        write(args.output / 'replay_receipt.json', receipt)
        print(json.dumps({'status': 'completed', 'stage': args.stage, 'selected_step': best['step'],
                          'correct': best['correct'], 'count': 300, 'test_generation': False}, indent=2))
    except BaseException as error:
        receipt.update(status='failed', error_type=type(error).__name__, error=str(error))
        write(args.output / 'replay_receipt.json', receipt)
        raise


if __name__ == '__main__':
    main()
