"""Verify the submitted artifacts without a GPU, model execution, or expression evaluation."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import math
import struct

ROOT = Path(__file__).resolve().parent
PINNED = {
    'adapter/adapter_model.safetensors': 'b5300b65e44926ed57ac11ecb34e3b2d02ac80bf9bdad71f8c0c88fc3e6fecf6',
    'adapter/adapter_config.json': '79089c29f9d2fa2db87bc8115f23551b81c59c47651a7e54461b72bf8cfbd55a',
    'submission.csv': '4b1cb58aa9ccb312a69fb6d21d4eaf4bcafdc7aaa226f0ef3104ec9842be6aee',
}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line]

def main():
    manifest = json.loads((ROOT / 'SHA256_MANIFEST.json').read_text(encoding='utf-8'))
    for rel, entry in manifest['files'].items():
        path = (ROOT / rel).resolve()
        assert path.is_relative_to(ROOT) and path.is_file(), rel
        assert sha(path) == entry['sha256'] and path.stat().st_size == entry['bytes'], rel
    for rel, expected in PINNED.items():
        assert sha(ROOT / rel) == expected, rel
    spec = importlib.util.spec_from_file_location('official_reward', ROOT / 'project/official/reward.py')
    reward = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reward)
    with (ROOT / 'adapter/adapter_model.safetensors').open('rb') as stream:
        header_size = struct.unpack('<Q', stream.read(8))[0]
        header = json.loads(stream.read(header_size))
    tensors = {k: v for k, v in header.items() if k != '__metadata__'}
    assert len(tensors) == 288 and all('lora_' in k for k in tensors)
    parameters = sum(math.prod(v['shape']) for v in tensors.values())
    assert parameters == 998400 <= 1000000
    predictions = read_lines(ROOT / 'final_evidence/validation/predictions.jsonl')
    assert len(predictions) == 300 and len({p['id'] for p in predictions}) == 300
    by_difficulty = {}
    correct = invalid = 0
    for p in predictions:
        answer = reward.parse_answer(p['generated_text'])
        assert answer == p['parsed_answer']
        ok = answer == int(p['reference_answer']) and answer != reward.INVALID
        assert ok == p['correct']
        assert p['completion_tokens_including_eos'] <= 128
        correct += ok
        invalid += answer == reward.INVALID
        by_difficulty[p['difficulty']] = by_difficulty.get(p['difficulty'], 0) + ok
    assert correct == 291 and invalid == 0 and by_difficulty == {'easy': 100, 'medium': 99, 'hard': 92}
    with (ROOT / 'submission.csv').open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ['id', 'answer']
        submission = list(reader)
    native = read_lines(ROOT / 'final_evidence/submission.jsonl')
    assert len(submission) == len(native) == len({r['id'] for r in submission}) == 600
    assert [r['id'] for r in submission] == [p['id'] for p in native]
    for r, p in zip(submission, native):
        answer = reward.parse_answer(p['generated_text'])
        assert answer != reward.INVALID and answer == int(r['answer']) == p['parsed_answer']
        assert p['completion_tokens_including_eos'] <= 128
    inference = json.loads((ROOT / 'final_evidence/submission.manifest.json').read_text(encoding='utf-8'))
    for rel, expected in inference['code_sha256'].items():
        assert sha(ROOT / 'project' / rel) == expected, 'Changed exact inference source: ' + rel
    assert inference['decoding']['do_sample'] is False
    assert inference['decoding']['num_beams'] == inference['decoding']['num_return_sequences'] == 1
    assert inference['decoding']['max_new_tokens'] == 128
    receipt = json.loads((ROOT / 'final_evidence/fresh_reproduction_receipt.json').read_text(encoding='utf-8'))
    assert receipt['passed'] and receipt['test_generation_invocations'] == 1 and receipt['retries'] == 0
    status = json.loads((ROOT / 'UPLOAD_STATUS.json').read_text(encoding='utf-8'))
    print(json.dumps({'artifact_integrity': 'passed', 'checked_files': len(manifest['files']),
        'validation_correct': correct, 'validation_count': 300, 'per_difficulty_correct': by_difficulty,
        'saved_LoRA_parameters': parameters, 'submission_rows': 600, 'invalid_predictions': 0,
        'new_training_or_inference': False, 'expressions_evaluated': False,
        'course_report_ready': status['course_report_ready'], 'remaining_fields': status['remaining_fields']}, indent=2))

if __name__ == '__main__':
    main()
