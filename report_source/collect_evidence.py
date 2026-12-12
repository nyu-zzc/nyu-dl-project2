"""CPU-only report evidence extraction. No model loading, generation or training.

Default is a readiness check. --collect requires the whole completed pipeline;
it never presents an intermediate SFT result as an eligible final result.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

PACKAGER_SHA = '9654bebc2b0e025bea95788f44409ed5973b9109b92a6c56d13d513564145da4'
VAL_SHA = '0c2139d34d23c79f4ba95cef71052e0a715ee4f5d57afa69df458c29d7916731'
STEPS = list(range(50, 301, 50))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def readiness(root):
    progress_path, selection_path = root / 'pipeline_progress.json', root / 'selection.json'
    progress = read(progress_path) if progress_path.exists() else {}
    selection = read(selection_path) if selection_path.exists() else {}
    completed = progress.get('completed', [])
    ready = progress.get('status') == selection.get('status') == 'completed' and len(completed) == 18
    return {'status': 'ready_for_verification' if ready else 'pending',
            'completed_stage_count': len(completed), 'required_stage_count': 18,
            'pipeline_status': progress.get('status', 'missing'),
            'selection_status': selection.get('status', 'missing'),
            'report_built': False, 'inference_executed': False, 'gpu_used': False}


def verify_manifest(folder, filename='manifest.json'):
    path = folder / filename
    m = read(path)
    need(m['status'] == 'completed', f'Incomplete stage: {folder.name}')
    for name, value in m.get('evidence_sha256', {}).items():
        need(sha(folder / name) == value, f'Changed evidence: {folder.name}/{name}')
    return m


def validation(folder, gold, parser):
    m = verify_manifest(folder, 'inference_manifest.json')
    need(m['data_sha256'] == VAL_SHA and m['count'] == 300, 'Wrong validation identity')
    need(m['max_new_tokens'] == 128 and m['do_sample'] is False and m['num_return_sequences'] == 1,
         'Unexpected inference protocol')
    predictions = jsonl(folder / 'predictions.jsonl')
    need(len(predictions) == len(gold) == 300, 'Validation must contain all 300 rows')
    difficulty = {d: {'count': 0, 'correct': 0} for d in ('easy', 'medium', 'hard')}
    correct = invalid = 0
    for row, pred in zip(gold, predictions):
        need(all(pred[k] == row[k] for k in ('id', 'expression', 'difficulty')), 'Changed source/order')
        answer = parser.parse_answer(pred['generated_text'])
        good = answer != parser.INVALID and answer == int(row['answer'])
        need(pred['parsed_answer'] == answer and pred['correct'] == good
             and pred['reference_answer'] == int(row['answer'])
             and pred['valid_format'] == (answer != parser.INVALID), 'Cached parser/label mismatch')
        need(0 < len(pred['completion_ids']) <= 128, 'Native output length outside protocol')
        difficulty[row['difficulty']]['count'] += 1
        difficulty[row['difficulty']]['correct'] += int(good)
        correct += good
        invalid += answer == parser.INVALID
    metrics = read(folder / 'metrics.json')
    need(metrics['correct'] == correct and metrics['invalid'] == invalid
         and metrics['per_difficulty'] == difficulty, 'Cached aggregate mismatch')
    return {'metrics': metrics, 'seconds': m['seconds'], 'predictions': predictions,
            'evidence_sha256': {n: sha(folder / n) for n in
                               ('metrics.json', 'predictions.jsonl', 'inference_manifest.json')}}


def reward_rows(records):
    need(len(records) == 300, 'All 300 reward records are required')
    out = []
    for index, row in enumerate(records):
        need(row['step_before_update'] == index, 'Reward steps are missing, duplicated or reordered')
        reward = float(row['mean_reward'])
        need(math.isfinite(reward) and 0 <= reward <= 1, 'Invalid recorded reward')
        counts = row['correct_per_group']
        need(len(counts) == 8 and all(isinstance(x, int) and 0 <= x <= 16 for x in counts), 'Group count mismatch')
        out.append({'step': index + 1, 'mean_reward': reward,
                    'sampled_correct': sum(counts), 'sampled_completions': 128,
                    'zero_reward_std_groups': row['zero_reward_std_groups'],
                    'generated_tokens': row['generated_tokens']})
    return out


def examples_for_report(final, sft3, sft1):
    # Deterministic display selection, not a training or checkpoint-selection rule.
    selected = []
    old = {x['id']: x for x in sft3}
    gains = [x for x in final if x['correct'] and not old[x['id']]['correct']]
    hard = [x for x in final if x['correct'] and x['difficulty'] == 'hard']
    for x in gains + hard:
        if x['id'] not in {y['prediction']['id'] for y in selected}:
            selected.append({'stage': 'selected GRPO', 'kind': 'success', 'prediction': x})
        if len(selected) == 2:
            break
    failures = [x for x in final if not x['correct']]
    selected.extend({'stage': 'selected GRPO', 'kind': 'failure', 'prediction': x} for x in failures[:2])
    if not failures:
        selected.extend({'stage': 'earlier SFT1 (not the final model)', 'kind': 'historical failure', 'prediction': x}
                        for x in [x for x in sft1 if not x['correct']][:2])
    return selected


def collect(root, data_dir):
    need(readiness(root)['status'] == 'ready_for_verification', 'Final report pending: all 18 stages and selection required')
    packager_path = root / 'package_candidate.py'
    need(sha(packager_path) == PACKAGER_SHA, 'Reviewed candidate-gate source changed')
    packager = load_module('r18_report_candidate_gate', packager_path)
    selection = read(root / 'selection.json')
    checkpoint = Path(selection['selected']['adapter'])
    gate = packager.verify_completed_candidate(root, checkpoint, data_dir)
    need(sha(data_dir / 'validation.csv') == VAL_SHA, 'Official validation required')
    with (data_dir / 'validation.csv').open(encoding='utf-8-sig', newline='') as f:
        gold = list(csv.DictReader(f))
    parser = load_module('r18_report_official_parser', root / 'project/official/reward.py')
    inventory = read(root / 'existing_baseline_inventory.json')
    need(inventory['status'] == 'completed' and inventory['passed'] is True, 'Baseline inventory incomplete')
    baselines = inventory['baselines'][:2]
    for baseline in baselines:
        for rec in baseline['evidence']:
            need(sha(rec['path']) == rec['sha256'], 'Historical baseline evidence changed')
    runs = checkpoint.parent.parent
    base = validation(runs / 'base_validation', gold, parser)
    sfts, collections = [], []
    for i in range(1, 4):
        folder = runs / f'sft_r{i}'
        m = verify_manifest(folder)
        plan = read(folder / 'plan.json')
        need(m['completed_steps'] == m['total_updates'] == plan['total_updates'], 'Incomplete SFT updates')
        audit = m['parameter_audit']
        need(audit['saved_lora_parameters'] == audit['trainable_parameters'] == 995328
             and audit['lora_tensors'] == 240 and m['base_unchanged'] is True, 'SFT parameter/freeze contract differs')
        log = jsonl(folder / 'training_log.jsonl')
        need(len(log) == plan['total_updates'], 'Incomplete SFT loss log')
        sfts.append({'round': i, 'plan': plan, 'completed_steps': m['completed_steps'],
                     'training_seconds': m['training_seconds'], 'gpu': m['gpu'],
                     'peak_allocated_gib': m['peak_allocated_gib'],
                     'manifest_sha256': sha(folder / 'manifest.json'),
                     'validation': validation(folder / 'validation', gold, parser),
                     'loss_log': [{k: x[k] for k in ('step', 'epoch', 'loss', 'supervised_completion_tokens')} for x in log]})
    for name in ['distill_r1', 'distill_r2', 'distill_r3', 'distill_weights']:
        folder = runs / name
        m = verify_manifest(folder)
        need(m['completed_sources'] == 1800 and m['generated_completions'] == 14400, 'Incomplete collection')
        collections.append({'name': name, **{k: m[k] for k in
            ('seed', 'temperature', 'seconds', 'gpu', 'correct_completions', 'generated_completions', 'generated_completion_tokens')},
            'manifest_sha256': sha(folder / 'manifest.json')})
    folder = checkpoint.parent
    m = verify_manifest(folder)
    audit = m['parameter_audit']
    need(audit['saved_lora_parameters'] == audit['trainable_parameters'] == 995328
         and audit['lora_tensors'] == 240 and m['base_unchanged'] is True, 'GRPO parameter contract differs')
    from safetensors import safe_open
    with safe_open(str(checkpoint / 'adapter_model.safetensors'), framework='pt', device='cpu') as f:
        saved_count = sum(math.prod(f.get_slice(k).get_shape()) for k in f.keys())
        saved_tensors = len(f.keys())
    need(saved_count == 995328 and saved_tensors == 240, 'Saved adapter count differs')
    evaluations = [{'step': step, **validation(folder / f'validation-{step}', gold, parser)} for step in STEPS]
    selected = next(x for x in evaluations if x['step'] == selection['selected']['step'])
    rewards = reward_rows(jsonl(folder / 'rollouts.jsonl'))
    need(sum(x['generated_tokens'] for x in rewards) == m['totals']['generated_tokens'], 'Rollout token total mismatch')
    protocol_review_path = root / 'repetition_penalty_protocol_review.json'
    protocol_review = read(protocol_review_path)
    need(protocol_review['status'] == 'completed' and protocol_review['passed'] is True, 'Generation protocol review incomplete')
    base_config = protocol_review['base_generation_config']
    need(sha(base_config['path']) == base_config['sha256'], 'Pinned generation config changed')
    need(m['actual_generation_config']['repetition_penalty'] == 1.0
         and protocol_review['round18_effective_protocol']['greedy_inference']['repetition_penalty'] == 1.1,
         'Recorded decoding protocol differs')
    grpo = {'plan': read(folder / 'plan.json'), 'training_seconds': m['training_seconds'], 'software': m['software'],
            'gpu': m['gpu'], 'totals': m['totals'], 'completed_steps': m['completed_steps'],
            'peak_allocated_gib': m['peak_allocated_gib'], 'actual_unique_sources': m['actual_unique_sources'],
            'manifest_sha256': sha(folder / 'manifest.json'), 'validation': evaluations, 'rewards': rewards}
    final = {'checkpoint_step': selected['step'], **selected,
             'adapter_files_sha256': selection['selected']['adapter_files_sha256'],
             'saved_lora_parameters': saved_count, 'saved_lora_tensors': saved_tensors,
             'examples': examples_for_report(selected['predictions'], sfts[-1]['validation']['predictions'], sfts[0]['validation']['predictions'])}
    comparisons = []
    for source in [{'name': 'SFT3', 'predictions': sfts[-1]['validation']['predictions']},
                   {'name': 'same-prompt base', 'predictions': base['predictions']}]:
        comparisons.append({'reference': source['name'],
                            'fixed_ids': [x['id'] for x, y in zip(selected['predictions'], source['predictions']) if x['correct'] and not y['correct']],
                            'regressed_ids': [x['id'] for x, y in zip(selected['predictions'], source['predictions']) if not x['correct'] and y['correct']]})
    failure_path = runs / 'sft_r1_failed_metadata/failure.json'
    setup_failure = {'receipt': read(failure_path), 'sha256': sha(failure_path)} if failure_path.exists() else None
    return {'schema': 1, 'status': 'completed', 'passed': True,
            'scope': 'CPU recomputation from completed saved artifacts; not another model run or independent seed',
            'candidate_gate': gate, 'baseline_inventory_sha256': sha(root / 'existing_baseline_inventory.json'),
            'baselines': baselines, 'base': base, 'sft': sfts, 'collections': collections, 'grpo': grpo,
            'final': final, 'comparisons': comparisons, 'prompt': read(root / 'prompt.json'),
            'generation_protocol': {'review_sha256': sha(protocol_review_path),
                                    'base_generation_config_sha256': base_config['sha256'],
                                    'effective': protocol_review['round18_effective_protocol'],
                                    'actual_grpo_generation_config': m['actual_generation_config']},
            'preserved_setup_failure': setup_failure,
            'source_sha256': read(root / 'pipeline_plan.json')['source_sha256'],
            'totals': {'successful_optimizer_updates': sum(x['completed_steps'] for x in sfts) + m['completed_steps'],
                       'successful_sft_updates': sum(x['completed_steps'] for x in sfts),
                       'grpo_updates': m['completed_steps'], 'full_validation_runs': 10,
                       'training_seconds': sum(x['training_seconds'] for x in sfts) + m['training_seconds'],
                       'collection_seconds': sum(x['seconds'] for x in collections),
                       'collection_completions': sum(x['generated_completions'] for x in collections),
                       'collection_tokens': sum(x['generated_completion_tokens'] for x in collections),
                       'validation_seconds': base['seconds'] + sum(x['validation']['seconds'] for x in sfts) + sum(x['seconds'] for x in evaluations)},
            'limitations': ['Single seed; reused development set; no held-out online score inferred.',
                            'Round-count variation also changes teacher, corpus and compute; no independent causal isolation.',
                            'Timing covers the completed R18 stages only, excluding earlier demo ancestry, unsuccessful setup and the larger prior search.',
                            'Final correctness does not establish every generated intermediate step as true.',
                            'No test predictions or labels are read by this report extractor.'],
            'gpu_used_by_extractor': False, 'new_inference_executed': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--round-root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--output', type=Path, default=Path(__file__).with_name('report_evidence.json'))
    p.add_argument('--collect', action='store_true')
    a = p.parse_args()
    if not a.collect:
        print(json.dumps(readiness(a.round_root)))
        return
    need(a.data_dir is not None, '--data-dir is required for official-label verification')
    evidence = collect(a.round_root.resolve(), a.data_dir.resolve())
    write(a.output, evidence)
    print(json.dumps({'status': 'completed', 'evidence_sha256': sha(a.output), 'correct': evidence['final']['metrics']['correct']}))


if __name__ == '__main__':
    main()
