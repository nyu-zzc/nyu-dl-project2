"""Run final selected-model delivery validation, then one native test pass.

No training, expression evaluation, answer replacement, or candidate selection.
The whole training pipeline must already be complete before this is invoked.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ENTRY_SHA = '78739612dc71c1e1cf02b4d5d151044660fb9b539d096dcddbad9d56b33463d1'
VAL_SHA = '0c2139d34d23c79f4ba95cef71052e0a715ee4f5d57afa69df458c29d7916731'
TEST_SHA = 'f2ecb6f6767e261ddc1e568c4621814af67b9ae1ed87b235e5419ad798da5896'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--data-dir', type=Path, required=True)
    a = p.parse_args()
    a.model = a.model.resolve()
    a.data_dir = a.data_dir.resolve()
    progress = read(ROOT / 'pipeline_progress.json')
    selection = read(ROOT / 'selection.json')
    need(progress['status'] == selection['status'] == 'completed'
         and len(progress['completed']) == 18, 'Complete training and six validation runs first')
    need(progress['selection_sha256'] == sha(ROOT / 'selection.json'), 'Selection changed')
    selected = selection['selected']
    adapter = Path(selected['adapter'])
    original = ROOT / 'runs/grpo' / ('validation-' + str(selected['step']))
    entry = ROOT / 'delivery/predict.py'
    review = read(ROOT / 'delivery/predict_source_review.json')
    need(review['status'] == 'completed' and review['passed'] is True, 'Generic entry needs source review')
    need(sha(entry) == ENTRY_SHA, 'Final inference entry changed')
    for n, h in selected['adapter_files_sha256'].items():
        need(sha(adapter / n) == h, 'Selected adapter changed')
    need(sha(a.data_dir / 'validation.csv') == VAL_SHA
         and sha(a.data_dir / 'test.csv') == TEST_SHA, 'Official data changed')
    for name in ['delivery_validation', 'final_test']:
        need(not (ROOT / name).exists(), 'Preserve existing output: ' + name)
    evidence_path = ROOT / 'delivery_equivalence.json'
    need(not evidence_path.exists(), 'Preserve existing equivalence receipt')
    common = [sys.executable, '-B', str(entry), '--model', str(a.model),
              '--prompt', str(ROOT / 'prompt.json'), '--adapter', str(adapter)]
    validation_command = common + ['--data', str(a.data_dir / 'validation.csv'),
                                   '--output', str(ROOT / 'delivery_validation')]
    print(json.dumps({'launching': 'delivery_validation', 'selected_step': selected['step']}), flush=True)
    result = subprocess.run(validation_command, stdout=(ROOT / 'logs/delivery_validation.log').open('w', encoding='utf-8'),
                            stderr=subprocess.STDOUT, cwd=ROOT)
    need(result.returncode == 0, 'Delivery validation failed; test not started')
    fresh = ROOT / 'delivery_validation'
    vm = read(fresh / 'inference_manifest.json')
    need(vm['status'] == 'completed' and vm['count'] == 300, 'Incomplete delivery validation')
    for name in ['predictions.jsonl', 'predictions.csv']:
        need(sha(original / name) == sha(fresh / name), 'Native delivery outputs differ: ' + name)
    need(read(original / 'metrics.json') == read(fresh / 'metrics.json'), 'Delivery metrics differ')
    receipt = {'status': 'completed', 'passed': True, 'selected_step': selected['step'],
        'count': 300, 'entrypoint_sha256': ENTRY_SHA,
        'original_validation_manifest_sha256': sha(original / 'inference_manifest.json'),
        'delivery_validation_manifest_sha256': sha(fresh / 'inference_manifest.json'),
        'selection_sha256': sha(ROOT / 'selection.json'),
        'exact_native_text_token_ids_and_predictions_match': True,
        'csv_bytes_match': True, 'metrics_match': True,
        'validation_command': validation_command,
        'comparison_files': {n: sha(fresh / n) for n in ['predictions.jsonl', 'predictions.csv', 'metrics.json']}}
    evidence_path.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'delivery_equivalence': 'passed', 'count': 300}), flush=True)
    need(sha(entry) == ENTRY_SHA, 'Final entrypoint changed after validation')
    test_command = common + ['--data', str(a.data_dir / 'test.csv'), '--output', str(ROOT / 'final_test')]
    print(json.dumps({'launching': 'one_final_test_pass', 'count': 600}), flush=True)
    result = subprocess.run(test_command, stdout=(ROOT / 'logs/final_test.log').open('w', encoding='utf-8'),
                            stderr=subprocess.STDOUT, cwd=ROOT)
    need(result.returncode == 0, 'Native test pass failed; preserve partial evidence')
    tm = read(ROOT / 'final_test/inference_manifest.json')
    need(tm['status'] == 'completed' and tm['count'] == 600, 'Incomplete native test pass')
    print(json.dumps({'status': 'completed', 'test_rows': 600,
                      'test_manifest_sha256': sha(ROOT / 'final_test/inference_manifest.json')}), flush=True)


if __name__ == '__main__':
    main()
