"""Round17 original GRPO with calibrated pure SGD or fresh AdamW1e-6 from own SFT56.

Fixed64 mu1 updates, independent frozen initializer reference, unchanged
official-train reward and native/token loss evidence. Standard short_eq prompt
contains no answer feedback. Conditional activation is owned by the outer
experiment runner; this entry never reads validation or test records.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import inspect
import json
import math
from pathlib import Path
import platform
import random
import re
import time

TRAIN_SHA256 = "091ec0cc4610cdcc061d90d5e816e4de31111988b66d01bc0e3e21f4ba3a10c6"
COMPLETIONS_PER_UPDATE = 128
MICRO_BATCH = 8
ACCUMULATION = 16
MAX_COMPLETION = 128
SCOPE_SHA256 = 'dbbaf674a6f075c4dceb39c84c7ff714e9069ec640c6fd7e5a4cc1d9e005a060'
SFT_SCOPE_SHA256 = 'e83e1f0a5602334b70f9a0cecf2d7714eac164062d678710353e80fb02fbc47f'
SFT56_SHA256 = {'adapter_model.safetensors':'a2aebf3615d446ec56f2e68b878ebc11fd374ee6285ae0b62cb684c23cb92afd','adapter_config.json':'416b67b37aace46cfb2501eece5fbf0cf98fb69d858dba7ccf16bda11b314ea5'}
SFT_MANIFEST_SHA256 = 'b1c84c3a9deb5293540263ecf725b0f48f4cda04b8002e60f1e410436b2a5789'
SFT_METADATA_SHA256 = '71152c87971716855afc02df7f034d247fd33bfa7c1a185fce43cda372cb7c2e'
SFT_METHOD = 'answer_conditioned_own_teacher_forward_kl_sft'
EXPECTED_PARAMETERS = 998400
EXPECTED_TENSORS = 288
EXTRA_MODULES = {'o_proj', 'gate_proj', 'up_proj', 'down_proj'}
TARGET_MODULES = {'q_proj', 'v_proj'} | EXTRA_MODULES
TENSOR_KEY = re.compile(r'base_model\.model\.model\.layers\.(\d+)\.(self_attn|mlp)\.(q_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.lora_(A|B)\.weight')
INITIAL_ADAPTER_SHA256 = {
    'adapter_model.safetensors': '2765f6b64a513f66a26e070a0d44af84efd387d7cf06637f27464a6b6ffd7b1f',
    'adapter_config.json': '24d73f4d441572112012e19447d1799244cdeec1bb27d5a54da0d11976aadf55',
}
TRAILING_INTEGER = re.compile(
    r"(?<![\w.,+\-])([+-]?[0-9]{1,6})"
    r"(?:\s*(?:\*\*|__|`{1,3}|\$))*\s*[.]?\s*"
    r"(?:(?:\*\*|__|`{1,3}|\$)\s*)*\Z", re.ASCII
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def append_json(path, value):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + '\n')


def source_schedule(source_count, group_size, updates, seed):
    """Return complete update chunks of (source_index, source_epoch, offset).

    Source epochs are independent shuffles without replacement. At a boundary
    an update can contain the same source from two different source epochs.
    This is intentional; no source is repeated before its epoch is exhausted.
    """
    require(source_count > 0 and group_size in (8, 16, 32) and updates > 0, 'Invalid schedule sizes')
    groups = COMPLETIONS_PER_UPDATE // group_size
    rng = random.Random(seed)
    draws, epoch = [], 0
    while len(draws) < updates * groups:
        order = list(range(source_count))
        rng.shuffle(order)
        draws.extend((index, epoch, offset) for offset, index in enumerate(order))
        epoch += 1
    draws = draws[:updates * groups]
    return [draws[i:i + groups] for i in range(0, len(draws), groups)]


class CoverageSampler:
    """Finite single-process sampler compatible with TRL 0.18.1 caching."""
    def __init__(self, source_count, group_size, optimizer_steps, seed, num_iterations=1):
        require(num_iterations in (1, 2) and optimizer_steps % num_iterations == 0, 'Whole1/2-iteration rollout cycles required')
        self.schedule = source_schedule(source_count, group_size, optimizer_steps // num_iterations, seed)
        self.group_size, self.repeats = group_size, ACCUMULATION * num_iterations

    def __iter__(self):
        for chunk in self.schedule:
            for _ in range(self.repeats):
                for index, _epoch, _offset in chunk:
                    for _ in range(self.group_size):
                        yield index

    def __len__(self):
        return len(self.schedule) * COMPLETIONS_PER_UPDATE * self.repeats


def load_train_rows(path):
    require(digest(path) == TRAIN_SHA256, 'Only the unchanged official train.csv is accepted; no validation/test/custom rows')
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        require({'id', 'expression', 'answer', 'difficulty'} <= set(reader.fieldnames or []), 'Training columns missing')
        rows = list(reader)
    require(len(rows) == len({r['id'] for r in rows}) == 1800, 'Expected 1800 unique official training rows')
    require(Counter(r['difficulty'] for r in rows) == {'easy': 600, 'medium': 600, 'hard': 600}, 'Unexpected training strata')
    for row in rows:
        require(row['id'].startswith('train_') and bool(row['expression'].strip()), 'Invalid training source')
        row['answer'] = int(row['answer'])
    return rows


def trailing_integer_for_training(text):
    """Original reasoning partial credit; never used for inference parsing."""
    if len(re.findall(r'(?im)^\s*FINAL\s*:', text)) > 1:
        return None
    stripped = text.strip()
    match = TRAILING_INTEGER.search(stripped)
    if match is None:
        return None
    prefix = stripped[:match.start()].rstrip()
    while prefix:
        marker = next((m for m in ('**', '__', '`', '$') if prefix.endswith(m)), None)
        if marker is None:
            break
        prefix = prefix[:-len(marker)].rstrip()
    if prefix and prefix[-1] in '/\\+-\u2212\u2013\u2014\ufe63\uff0d\uff0b\ufe62\u2044\u2215':
        return None
    return int(match.group(1))


def score_completion(text, label, official_parser, invalid=-999999):
    predicted = official_parser(text)
    valid = predicted != invalid
    correct = valid and predicted == int(label)
    unformatted_match = not valid and trailing_integer_for_training(text) == int(label)
    reward = 1.0 if correct else .05 if valid else .25 if unformatted_match else 0.0
    return {'reward': reward, 'official_correct': correct, 'valid': valid,
            'unformatted_label_match': unformatted_match}


def audit_policy(model):
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    require(trainable and all('.lora_A.' in n or '.lora_B.' in n for n, _ in trainable), 'Only LoRA A/B may be trainable')
    count = sum(p.numel() for _, p in trainable)
    saved_count = sum(p.numel() for n, p in model.named_parameters() if '.lora_A.' in n or '.lora_B.' in n)
    require(count == saved_count and count <= 1_000_000, 'All saved LoRA parameters must be trained and fit the 1M cap')
    require(all(p.dtype.is_floating_point and str(p.dtype) == 'torch.float32' for _, p in trainable), 'LoRA parameters must be FP32')
    return {'trainable_parameters': count, 'saved_adapter_parameters': saved_count,
            'base_weights_frozen': True, 'only_lora_A_B_trainable': True,
            'trainable_tensors': {n: list(p.shape) for n, p in trainable}}


def adapter_tensor_hash(model):
    value = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if '.lora_A.' in name or '.lora_B.' in name:
            value.update(name.encode())
            value.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def detached_ratio_details(policy_logps, behavior_logps, advantages, epsilon, epsilon_high, reference_logps=None):
    """Audit actual detached loss operands without changing the inherited loss."""
    import torch
    policy = policy_logps.detach()
    behavior = policy if behavior_logps is None else behavior_logps.detach()
    ratio = torch.exp(policy - behavior)
    low = (ratio < 1 - epsilon) & (advantages.unsqueeze(1) < 0)
    high = (ratio > 1 + epsilon_high) & (advantages.unsqueeze(1) > 0)
    kl = None if reference_logps is None else (
        torch.exp(reference_logps.detach() - policy) - (reference_logps.detach() - policy) - 1)
    return {'policy_logps': policy, 'behavior_logps': behavior, 'ratio': ratio,
            'low_clipped': low, 'high_clipped': high, 'kl': kl}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def expected_shape(module, kind):
    rank = 8 if module in ('q_proj', 'v_proj') else 1
    input_size = 4864 if module == 'down_proj' else 896
    output_size = 128 if module == 'v_proj' else 4864 if module in ('gate_proj', 'up_proj') else 896
    return [rank, input_size] if kind == 'A' else [output_size, rank]


def verify_architecture(config, tensors):
    """Check every saved learned tensor on CPU without constructing the model."""
    import torch
    require(set(config['target_modules']) == TARGET_MODULES and config['r'] == 8
            and config['lora_alpha'] == 16 and config['rank_pattern'] == {m: 1 for m in EXTRA_MODULES}
            and config['alpha_pattern'] == {m: 2 for m in EXTRA_MODULES}
            and config['lora_dropout'] == 0 and config['bias'] == 'none'
            and config['task_type'] == 'CAUSAL_LM' and config['peft_type'] == 'LORA',
            'Initializer must preserve the accepted288998400-parameter architecture/scaling')
    require(not any(config.get(key) for key in ('modules_to_save', 'use_dora', 'use_rslora', 'lora_bias',
                'fan_in_fan_out', 'exclude_modules', 'layers_to_transform', 'layers_pattern', 'layer_replication',
                'use_qalora', 'trainable_token_indices', 'target_parameters', 'loftq_config', 'corda_config', 'eva_config')),
            'Unexpected learned modules, LoRA variant or layer restriction')
    require(len(tensors) == EXPECTED_TENSORS and sum(t.numel() for t in tensors.values()) == EXPECTED_PARAMETERS,
            'Saved learned tensor count or parameter cap differs')
    identities = set()
    for name, tensor in tensors.items():
        match = TENSOR_KEY.fullmatch(name)
        require(match is not None, 'Unknown learned tensor: ' + name)
        layer, block, module, kind = match.groups()
        require(block == ('self_attn' if module in ('q_proj', 'v_proj', 'o_proj') else 'mlp'), 'Incorrect projection block')
        identities.add((int(layer), module, kind))
        require(list(tensor.shape) == expected_shape(module, kind) and tensor.dtype == torch.float32
                and bool(torch.isfinite(tensor).all()), 'Saved LoRA shape/dtype/finite value differs')
    require(identities == {(layer, module, kind) for layer in range(24) for module in TARGET_MODULES for kind in ('A', 'B')},
            'Saved LoRA layer coverage differs')


def verify_runtime_parameters(audit):
    require(audit['trainable_parameters'] == audit['saved_adapter_parameters'] == EXPECTED_PARAMETERS
            and len(audit['trainable_tensors']) == EXPECTED_TENSORS
            and audit['base_weights_frozen'] is True and audit['only_lora_A_B_trainable'] is True,
            'Every accepted LoRA A/B must train while base remains frozen')
    for name, shape in audit['trainable_tensors'].items():
        match = TENSOR_KEY.fullmatch(name.replace('.default.', '.'))
        require(match is not None, 'Unexpected trainable tensor')
        _, _, module, kind = match.groups()
        require(shape == expected_shape(module, kind), 'Runtime LoRA rank/shape differs')


def verify_adapter_spec(path, adapter, arm):
    import torch
    from safetensors.torch import load_file
    path, adapter = Path(path), Path(adapter)
    root = Path(__file__).resolve().parents[1]
    require(digest(root / 'experiment_scope.json') == SCOPE_SHA256, 'Declared Round17 scope changed')
    spec = read_json(path)
    require(spec.get('schema') == 1 and spec.get('phase') == 'optimizer_grpo'
            and spec.get('prompt') == 'short_eq' and spec.get('scope_sha256') == SCOPE_SHA256
            and spec.get('expected_parameters') == EXPECTED_PARAMETERS
            and spec.get('expected_trainable_tensors') == EXPECTED_TENSORS, 'Wrong fixed SFT56 specification')
    require(spec.get('arm') == arm and spec.get('optimizer') == {'sgd_matched':'sgd','adam_small':'adamw'}[arm] and spec.get('adam_reference_lr') == 1e-6 and 'optimizer_handoff' not in spec, 'Optimizer arm/recipe differs or forbidden inherited state')
    hashes = spec.get('initializer_sha256')
    require(hashes == SFT56_SHA256 and all(digest(adapter / n) == h for n,h in hashes.items()), 'Exact SFT56 weights/config required')
    verify_architecture(read_json(adapter / 'adapter_config.json'), load_file(str(adapter / 'adapter_model.safetensors'), device='cpu'))
    lineage = spec.get('sft_lineage')
    require(isinstance(lineage, dict) and lineage.get('selected_step') == 56, 'Fixed SFT56 lineage')
    manifest_path = Path(lineage['manifest_path'])
    require(digest(manifest_path) == lineage['manifest_sha256'] == SFT_MANIFEST_SHA256
            and adapter.resolve() == (manifest_path.parent / 'checkpoint-56').resolve(), 'Exact prior SFT manifest/path')
    require(digest(adapter / 'experiment_metadata.json') == lineage['checkpoint_metadata_sha256'] == SFT_METADATA_SHA256, 'Fixed SFT56 metadata')
    manifest, metadata = read_json(manifest_path), read_json(adapter / 'experiment_metadata.json')
    sft_source_sha = digest(Path(__file__).parent / 'train_privileged_sft.py')
    require(manifest['status'] == 'completed' and manifest['completed_steps'] == manifest['total_updates'] == 113
            and manifest['method'] == SFT_METHOD and manifest['train_sha256'] == TRAIN_SHA256
            and manifest['scope_sha256'] == SFT_SCOPE_SHA256
            and manifest['initial_adapter_files_sha256'] == INITIAL_ADAPTER_SHA256
            and manifest['code_sha256']['train_privileged_sft.py'] == sft_source_sha, 'Completed original SFT lineage')
    verify_runtime_parameters(manifest['parameter_audit'])
    require(metadata['phase'] == 'sft_warm_start' and metadata['completed_steps'] == 56
            and metadata['driver_sha256'] == sft_source_sha and metadata['scope_sha256'] == SFT_SCOPE_SHA256
            and metadata['plan_sha256'] == manifest['plan_sha256'] and metadata['adapter_sha256'] == hashes
            and metadata['trainable_parameters'] == metadata['all_learned_parameters'] == EXPECTED_PARAMETERS
            and metadata['all_lora_tensors'] == EXPECTED_TENSORS, 'Original SFT56 metadata binding')
    return {'adapter_spec_sha256': digest(path), 'scope_sha256': SCOPE_SHA256, 'phase': 'optimizer_grpo',
            'initializer_sha256': hashes, 'sft_lineage': lineage, 'sft_source_sha256': sft_source_sha,
            'expected_parameters': EXPECTED_PARAMETERS, 'expected_trainable_tensors': EXPECTED_TENSORS,
            'all_saved_tensor_shapes_verified': True}


def verify_activation():
    root = Path(__file__).resolve().parents[1]
    activation, lock = read_json(root / 'activation.json'), read_json(root / 'execution_lock.json')
    require(activation['status'] == 'activated' and activation['scope_sha256'] == SCOPE_SHA256
            and type(activation['best_correct']) is int and 0 <= activation['best_correct'] < 291
            and activation['all3validation'] is True and activation['actual_completed'] is True,
            'Conditional R17 activation not granted')
    require(lock['status'] == 'locked_before_training' and lock['scope_sha256'] == SCOPE_SHA256
            and lock['activation_sha256'] == digest(root / 'activation.json'), 'Pre-training execution lock differs')
    mapping = activation['round16_evidence_sha256']
    require(mapping == lock['historical_prerequisites_sha256'] and bool(mapping), 'Activation evidence map differs')
    required = {'round16/execution_completed.json', 'round16/candidate_results.json', 'round16/actual_joint_handoff_dense_audit.json'}
    require(required.issubset(mapping), 'Missing prior completion/actual evidence')
    for base, hashes in ((root.parent, mapping), (root, lock['source_sha256'])):
        for name, expected in hashes.items():
            file = (base / name).resolve()
            require(file.is_relative_to(base.resolve()) and digest(file) == expected, 'Bound activation/source changed: ' + name)
    require(activation['execution_completed_sha256'] == digest(root.parent / 'round16/execution_completed.json')
            and activation['round16_scope_sha256'] == digest(root.parent / 'round16/experiment_scope.json'), 'Prior completion/scope differs')
    review = read_json(root / 'source_review.json')
    require(review['status'] == 'completed' and review['passed'] is True and review['scope_sha256'] == SCOPE_SHA256
            and lock['source_review_sha256'] == digest(root / 'source_review.json'), 'Independent source review differs')
    return {'activation_sha256': digest(root / 'activation.json'), 'execution_lock_sha256': digest(root / 'execution_lock.json'),
            'source_review_sha256': digest(root / 'source_review.json'), 'prior_best_correct': activation['best_correct'],
            'prior_validation_or_test_records_used_for_optimization': False}



def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--init-adapter', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--adapter-spec', type=Path, required=True)
    parser.add_argument('--arm', choices=['sgd_matched','adam_small'], required=True)
    parser.add_argument('--group-size', type=int, choices=[8], default=8)
    parser.add_argument('--steps', type=int, default=64, help='Optimizer updates, not rollout count')
    parser.add_argument('--num-iterations', type=int, choices=[1], default=1)
    parser.add_argument('--epsilon', type=float, default=.2)
    parser.add_argument('--epsilon-high', type=float, default=.2)
    parser.add_argument('--lr', type=float, default=1e-6)
    parser.add_argument('--beta', type=float, default=.02)
    parser.add_argument('--temperature', type=float, default=1.2)
    parser.add_argument('--loss-type', choices=['grpo', 'dr_grpo'], default='grpo')
    parser.add_argument('--scale-rewards', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--save-steps', type=int, default=16)
    parser.add_argument('--seed', type=int, default=2102)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--gradient-checkpointing', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    require(args.steps > 0 and args.save_steps > 0 and args.threads > 0, 'Steps and threads must be positive')
    require(args.steps % args.num_iterations == 0 and args.save_steps % args.num_iterations == 0,
            'Training and saved checkpoints must end at complete rollout-reuse cycles')
    require(math.isfinite(args.epsilon) and math.isfinite(args.epsilon_high)
            and 0 < args.epsilon < 1 and 0 < args.epsilon_high < 1, 'Invalid ratio clipping bounds')
    require(all(math.isfinite(x) for x in (args.lr, args.beta, args.temperature))
            and args.lr > 0 and args.beta >= 0 and args.temperature > 0, 'Invalid numeric hyperparameter')
    require(not args.output.exists(), 'Output already exists; choose a fresh run directory')
    require((args.init_adapter / 'adapter_model.safetensors').is_file(), 'Initial adapter weights missing')
    require((args.init_adapter / 'adapter_config.json').is_file(), 'Initial adapter config missing')
    require(args.steps == 64 and args.save_steps == 16 and args.num_iterations == 1 and args.group_size == 8
            and args.seed == 2102 and args.lr == 1e-6 and args.beta == .02 and args.temperature == 1.2
            and args.epsilon == args.epsilon_high == .2 and args.loss_type == 'grpo' and args.scale_rewards is True
            and args.gradient_checkpointing is False, 'Round17 requires the fixed original GRPO recipe and Adam reference LR1e-6')
    import torch
    torch.set_num_threads(args.threads)
    args.adapter_audit = verify_adapter_spec(args.adapter_spec, args.init_adapter, args.arm)
    return args


def main(argv=None):
    args = parse_args(argv)
    rows = load_train_rows(args.train)
    rollout_count = args.steps // args.num_iterations
    schedule = source_schedule(len(rows), args.group_size, rollout_count, args.seed)
    source_draws = [draw for chunk in schedule for draw in chunk]
    coverage = Counter(draw[0] for draw in source_draws)
    plan = {'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            'train_sha256': TRAIN_SHA256, 'train_count': len(rows), 'source_groups': len(source_draws),
            'planned_unique_sources': len(coverage), 'planned_complete_source_epochs': len(source_draws) // len(rows),
            'groups_per_rollout': COMPLETIONS_PER_UPDATE // args.group_size,
            'completions_per_optimizer_update': COMPLETIONS_PER_UPDATE,
            'planned_optimizer_steps': args.steps, 'planned_fresh_rollouts': rollout_count,
            'planned_generated_completions': rollout_count * COMPLETIONS_PER_UPDATE,
            'planned_completion_loss_uses': args.steps * COMPLETIONS_PER_UPDATE,
            'fresh_source_groups': rollout_count * (COMPLETIONS_PER_UPDATE // args.group_size),
            'optimizer_source_group_uses': args.steps * (COMPLETIONS_PER_UPDATE // args.group_size),
            'initial_adapter_files_sha256': args.adapter_audit['initializer_sha256'],
            'adapter_spec_sha256': args.adapter_audit['adapter_spec_sha256'],
            'scope_sha256': SCOPE_SHA256, 'phase': args.adapter_audit['phase'],
            'micro_batch': MICRO_BATCH, 'accumulation': ACCUMULATION,
            'sampler': 'independent shuffled source epochs without replacement; cross-boundary tails retained',
            'source_schedule_sha256': hashlib.sha256(json.dumps(schedule, separators=(',', ':')).encode()).hexdigest(),
            'source_schedule': schedule, 'reward_values': [0.0, .05, .25, 1.0],
            'validation_or_test_used_for_training': False, 'resume_supported': False,
            'method': 'Original outcome GRPO with fresh pure-SGD first-step displacement calibration or fresh AdamW1e-6; no dense objective or inherited optimizer states',
            'arm':args.arm, 'adam_reference_lr':1e-6, 'optimizer_state_inherited':False,
            'budget_comparison': 'Each new arm has64updates/8192 native completions. Only the first SGD displacement targets fresh AdamW1e-6; later update norms/total distance are not matched. CPU clone adds no model forwards.',
            'old_policy': 'mu1 detached-current behavior; separate independent KL reference is the unchanged initializer of this GRPO arm.',
            'ratio_note': 'mu1 detached current logps give numerical ratio1 and clip0 while retaining policy-gradient derivatives.'}
    if args.dry_run:
        print(json.dumps({k: v for k, v in plan.items() if k != 'source_schedule'}, indent=2))
        return

    activation_binding = verify_activation()
    import torch
    from optimizer_calibration import fresh_optimizer, optimizer_receipt, unwrap_scheduler, UpdateMonitor
    from train_privileged_sft import model_tensor_hashes
    from datasets import Dataset
    from transformers import TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer
    from common import load_model, prompt_manifest, prompt_messages, MODEL_ID, MODEL_REVISION, MODEL_WEIGHTS_SHA256
    from official.reward import parse_answer, INVALID
    from snapshot_guard import load_snapshot_manifest

    require(version('trl') == '0.18.1', 'This buffered-generation implementation requires TRL 0.18.1')
    require(torch.cuda.is_available(), 'CUDA is required for this training entrypoint')
    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    model, tokenizer = load_model(args.model, adapter_path=str(args.init_adapter), trainable=True,
                                  gradient_checkpointing=args.gradient_checkpointing, cpu_threads=args.threads)
    reference, _ = load_model(args.model, adapter_path=str(args.init_adapter), trainable=False, cpu_threads=args.threads)
    reference.requires_grad_(False)
    reference.eval()
    require(not {p.data_ptr() for p in model.parameters()}.intersection(p.data_ptr() for p in reference.parameters()),
            'Reference must have storage independent from policy')
    policy_audit = audit_policy(model)
    verify_runtime_parameters(policy_audit)
    print(json.dumps({'status': 'initialization_audited', 'trainable_parameters': policy_audit['trainable_parameters'],
                      'base_weights_frozen': True, 'planned_unique_sources': len(coverage)}), flush=True)
    init_policy_hash = adapter_tensor_hash(model)
    reference_hash = adapter_tensor_hash(reference)
    require(init_policy_hash == reference_hash, 'Reference adapter differs from initialization')
    initial_policy_full = model_tensor_hashes(model)
    initial_reference_full = model_tensor_hashes(reference)
    require(initial_policy_full == initial_reference_full, 'Independent initializer/reference full tensors differ')
    update_monitor = UpdateMonitor(args.arm)
    args.output.mkdir(parents=True)
    prompt = prompt_manifest('short_eq')
    write_json(args.output / 'prompt_template.json', prompt)
    write_json(args.output / 'plan.json', plan)
    manifest = {'status': 'initialized', 'plan_sha256': digest(args.output / 'plan.json'),
                'arguments': plan['arguments'], 'train_sha256': TRAIN_SHA256, 'prompt': prompt,
                'base_model_id': MODEL_ID, 'base_model_revision': MODEL_REVISION,
                'base_weights_sha256': MODEL_WEIGHTS_SHA256,
                'base_files_sha256_verified': {n: v['sha256'] for n, v in load_snapshot_manifest()['files'].items()},
                'parameter_audit': policy_audit, 'reference_independent_frozen_initial_adapter': True,
                'arm':args.arm, 'optimizer_state_inherited':False, 'source_optimizer_file_read':False,
                'activation_binding':activation_binding, 'initial_policy_full_hashes':initial_policy_full,
                'initial_reference_full_hashes':initial_reference_full,
                'scope_sha256': SCOPE_SHA256, 'phase': args.adapter_audit['phase'],
                'adapter_spec_sha256': args.adapter_audit['adapter_spec_sha256'], 'sft_lineage': args.adapter_audit['sft_lineage'],
                'initial_adapter_tensor_sha256': init_policy_hash, 'initial_reference_tensor_sha256': reference_hash,
                'initial_adapter_files_sha256': {n: digest(args.init_adapter / n) for n in ['adapter_config.json', 'adapter_model.safetensors']},
                'code_sha256': {n: digest(Path(__file__).parent / n) for n in
                               ['train_optimizer_grpo.py', 'optimizer_calibration.py', 'train_continuation_grpo.py', 'train_privileged_sft.py', 'train_reuse_grpo.py', 'train_coverage.py', 'common.py', 'official/reward.py', 'snapshot_guard.py', 'base_snapshot_manifest.json']},
                'trl_trainer_sha256': digest(inspect.getfile(GRPOTrainer)),
                'software': {n: version(n) for n in ['torch', 'transformers', 'trl', 'peft', 'accelerate', 'datasets']},
                'python': platform.python_version(), 'gpu': torch.cuda.get_device_name(),
                'cuda_version': torch.version.cuda, 'max_completion_tokens': MAX_COMPLETION}
    write_json(args.output / 'manifest.json', manifest)
    dataset = Dataset.from_list([{'prompt': prompt_messages(row['expression'], 'short_eq'), 'answer': row['answer'],
                                 'source_index': i, 'source_id': row['id'], 'difficulty': row['difficulty']}
                                for i, row in enumerate(rows)])
    pending, active_evidence, seen, totals = {}, {}, Counter(), Counter()
    used_by_step, ratio_by_step = {}, {}

    def reasoning_reward(completions, answer, source_index, **kwargs):
        require('scored' not in pending, 'Unexpected multiple reward calls per rollout')
        texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
        require(len(texts) == len(answer) == len(source_index) == COMPLETIONS_PER_UPDATE, 'Reward batch mismatch')
        require(source_index == pending['source_indices'], 'Reward source ordering differs from generation')
        scored = [score_completion(t, int(a), parse_answer, INVALID) for t, a in zip(texts, answer)]
        native = kwargs['completion_ids']
        require(len(native) == len(texts), 'Native completion count mismatch')
        for text, token_ids in zip(texts, native):
            require(tokenizer.decode(token_ids, skip_special_tokens=True) == text, 'Native completion/text mismatch')
        pending['scored'] = scored
        pending['texts'], pending['native_ids'] = texts, native
        return [item['reward'] for item in scored]

    class CoverageTrainer(GRPOTrainer):
        _loss_capture = None

        def create_optimizer(self):
            parent = super().create_optimizer()
            require(not getattr(self, '_fresh_optimizer_ready', False), 'Optimizer creation may occur only once')
            require(adapter_tensor_hash(self.model) == init_policy_hash, 'Model changed before fresh optimizer creation')
            named = [(n,p) for n,p in self.model.named_parameters() if p.requires_grad]
            self.optimizer = fresh_optimizer(parent, named, args.arm)
            receipt = optimizer_receipt(self.optimizer, named, args.arm, 0)
            receipt.update(initial_model_adapter_tensor_sha256=init_policy_hash, initial_adapter_files_sha256=args.adapter_audit['initializer_sha256'],
                           source_optimizer_file_read=False, optimizer_state_was_empty=True,
                           lr_is_placeholder_until_first_gradient=args.arm == 'sgd_matched')
            write_json(args.output / 'optimizer_initialization.json', receipt)
            self._fresh_optimizer_ready = True
            return self.optimizer

        def create_scheduler(self, num_training_steps, optimizer=None):
            require(num_training_steps == args.steps == 64 and getattr(self, '_fresh_optimizer_ready', False), 'Fresh optimizer must precede new64 scheduler')
            result = super().create_scheduler(num_training_steps, optimizer=optimizer)
            require(self.lr_scheduler.last_epoch == 0 and self.lr_scheduler.base_lrs == [1e-6,1e-6]
                    and all(g['lr'] == 1e-6 for g in self.optimizer.param_groups), 'Unexpected scheduler initialization')
            write_json(args.output / 'scheduler_initialization.json', {'status':'completed','passed':True,
                       'scheduler_state_dict':self.lr_scheduler.state_dict(), 'trainer_global_step':self.state.global_step,
                       'new_total_steps':64, 'initial_learning_rates':[float(g['lr']) for g in self.optimizer.param_groups],
                       'source_scheduler_loaded':False,'placeholder_until_actual_first_gradient':args.arm == 'sgd_matched'})
            return result

        def _get_train_sampler(self, dataset=None):
            require(self.accelerator.num_processes == 1, 'Only one training process is supported')
            return CoverageSampler(len(rows), args.group_size, args.steps, args.seed, args.num_iterations)

        def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None):
            result = super()._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep, batch_size)
            if self._loss_capture is not None:
                self._loss_capture.append(result.detach())
            return result

        def _compute_loss(self, model, inputs):
            require(self.model.training and self._loss_capture is None, 'Only serial training loss calls are supported')
            require(self.args.delta is None and not self.use_liger_loss, 'Unexpected alternative ratio/loss implementation')
            self._loss_capture = []
            try:
                # Preserve the installed TRL objective and its exact gradients.
                loss = super()._compute_loss(model, inputs)
                captured = self._loss_capture
            finally:
                self._loss_capture = None
            require(len(captured) == (2 if self.beta != 0 else 1), 'Policy/reference log-probability capture changed')
            policy_logps = captured[0]
            reference_logps = captured[1] if self.beta != 0 else None
            behavior = inputs['old_per_token_logps']
            require((behavior is None) == (args.num_iterations == 1), 'Behavior-policy probability cache contract changed')
            details = detached_ratio_details(policy_logps, behavior, inputs['advantages'],
                                             self.epsilon_low, self.epsilon_high, reference_logps)
            mask = inputs['completion_mask'].bool()
            require(bool(torch.isfinite(details['ratio'][mask]).all()), 'Nonfinite importance ratio')
            step = self.state.global_step
            rollout = step // args.num_iterations
            iteration = step % args.num_iterations
            microbatch = (self._step - 1) % ACCUMULATION
            used = used_by_step.setdefault(step, Counter())
            summary = ratio_by_step.setdefault(step, {'tokens': 0, 'ratio_sum': 0., 'ratio_min': math.inf,
                'ratio_max': -math.inf, 'low_clipped_tokens': 0, 'high_clipped_tokens': 0, 'kl_sum': 0., 'microbatches': 0})
            with (args.output / 'token_ratios.jsonl').open('a', encoding='utf-8') as stream:
                for local, evidence_id in enumerate(inputs['evidence_index'].tolist()):
                    require(evidence_id in active_evidence and evidence_id // 128 == rollout, 'Loss uses stale/unknown rollout evidence')
                    original = active_evidence[evidence_id]
                    actual_ids = inputs['completion_ids'][local][mask[local]].tolist()
                    require(actual_ids == original['completion_ids'], 'Cached completion tokens changed between updates')
                    require(float(inputs['advantages'][local]) == original['advantage'], 'Cached group advantage changed during reuse')
                    if behavior is not None:
                        require(torch.equal(behavior[local][mask[local]].detach().cpu(), original['behavior_logps_tensor']),
                                'Behavior old log-probabilities changed during reuse')
                    used[evidence_id] += 1
                    require(used[evidence_id] == 1, 'A completion was trained twice in one optimizer update')
                    token_ratio = details['ratio'][local][mask[local]]
                    low, high = details['low_clipped'][local][mask[local]], details['high_clipped'][local][mask[local]]
                    per_token_kl = details['kl'][local][mask[local]] if details['kl'] is not None else None
                    record = {'optimizer_step_before_update': step, 'rollout_id': rollout, 'reuse_iteration': iteration,
                        'microbatch': microbatch, 'evidence_id': evidence_id, 'source_index': original['source_index'],
                        'source_id': original['source_id'], 'advantage': original['advantage'],
                        'completion_ids': actual_ids, 'policy_logps': details['policy_logps'][local][mask[local]].tolist(),
                        'behavior_logps': details['behavior_logps'][local][mask[local]].tolist(),
                        'behavior_is_detached_current': behavior is None, 'logps_dtype': str(policy_logps.dtype),
                        'behavior_logps_dtype': str(details['behavior_logps'].dtype), 'ratio_dtype': str(details['ratio'].dtype),
                        'ratio': token_ratio.tolist(), 'low_clipped': low.tolist(), 'high_clipped': high.tolist(),
                        'reference_logps': reference_logps[local][mask[local]].tolist() if reference_logps is not None else None,
                        'per_token_kl': per_token_kl.tolist() if per_token_kl is not None else None}
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                    summary['tokens'] += len(actual_ids)
                    summary['ratio_sum'] += float(token_ratio.double().sum())
                    summary['ratio_min'] = min(summary['ratio_min'], float(token_ratio.min()))
                    summary['ratio_max'] = max(summary['ratio_max'], float(token_ratio.max()))
                    summary['low_clipped_tokens'] += int(low.sum())
                    summary['high_clipped_tokens'] += int(high.sum())
                    summary['kl_sum'] += float(per_token_kl.double().sum()) if per_token_kl is not None else 0.
            summary['microbatches'] += 1
            totals.update(completion_loss_uses=8, completion_token_loss_uses=int(mask.sum()))
            return loss

        def _generate_and_score_completions(self, inputs):
            require(self.model.training and len(inputs) == 128, 'Only fixed training rollout batches are allowed')
            require(self.num_iterations == args.num_iterations and self.args.steps_per_generation == self.args.gradient_accumulation_steps == 16,
                    'TRL generation-buffer contract changed')
            rollout = totals['fresh_rollouts']
            update = self.state.global_step
            require(rollout < len(schedule) and update == rollout * args.num_iterations, 'Fresh rollout/optimizer counter mismatch')
            expected = [draw[0] for draw in schedule[rollout] for _ in range(args.group_size)]
            actual = [item['source_index'] for item in inputs]
            require(actual == expected, 'Actual dataloader sources differ from frozen coverage schedule')
            for item in inputs:
                row = rows[item['source_index']]
                require(item['source_id'] == row['id'] and int(item['answer']) == row['answer']
                        and item['prompt'] == prompt_messages(row['expression'], 'short_eq'), 'Training source binding failed')
            pending.clear()
            pending['source_indices'] = actual
            result = super()._generate_and_score_completions(inputs)
            require('scored' in pending, 'Reward evidence missing')
            rewards = torch.tensor([x['reward'] for x in pending['scored']], device=result['advantages'].device).reshape(-1, args.group_size)
            advantages = rewards - rewards.mean(1, keepdim=True)
            if args.scale_rewards:
                advantages = advantages / (rewards.std(1, keepdim=True) + 1e-4)
            require(torch.equal(advantages.flatten(), result['advantages']), 'Returned advantages differ from captured reward')
            old_logps = result['old_per_token_logps']
            require((old_logps is None) == (args.num_iterations == 1), 'TRL did not produce the expected behavior probabilities')
            if old_logps is not None:
                require(not old_logps.requires_grad and old_logps.shape == result['completion_ids'].shape,
                        'Behavior log-probabilities must be detached and token-aligned')
            native_ids = [ids[mask.bool()].tolist() for ids, mask in zip(result['completion_ids'], result['completion_mask'])]
            require(native_ids == pending['native_ids'] and all(0 < len(ids) <= 128 for ids in native_ids), 'Native completion evidence mismatch')
            active_evidence.clear()
            with (args.output / 'raw_completions.jsonl').open('a', encoding='utf-8') as stream:
                for position, (source, ids, text, score) in enumerate(zip(actual, native_ids, pending['texts'], pending['scored'])):
                    evidence_id = rollout * 128 + position
                    token_mask = result['completion_mask'][position].bool()
                    old = old_logps[position][token_mask].detach().cpu().clone() if old_logps is not None else None
                    active_evidence[evidence_id] = {'source_index': source, 'source_id': rows[source]['id'],
                        'completion_ids': ids, 'advantage': float(result['advantages'][position]), 'behavior_logps_tensor': old}
                    stream.write(json.dumps({'optimizer_step_at_generation': update, 'rollout_id': rollout,
                        'position': position, 'evidence_id': evidence_id, 'source_index': source, 'source_id': rows[source]['id'],
                        'expression': rows[source]['expression'], 'label': rows[source]['answer'],
                        'completion_ids': ids, 'generated_text': text, 'parsed_answer': parse_answer(text), **score,
                        'advantage': float(result['advantages'][position]),
                        'behavior_logps': old.tolist() if old is not None else None,
                        'behavior_logps_dtype': str(old.dtype) if old is not None else None}, ensure_ascii=False) + '\n')
            result['evidence_index'] = torch.arange(rollout * 128, (rollout + 1) * 128, device=result['advantages'].device)
            counts = [sum(x['official_correct'] for x in pending['scored'][i:i + args.group_size])
                      for i in range(0, 128, args.group_size)]
            for source, epoch, offset in schedule[rollout]:
                seen[source] += 1
            generated_tokens = int(result['completion_mask'].sum().item())
            totals.update(fresh_rollouts=1, generated_completions=128, generated_completion_tokens=generated_tokens,
                          source_groups=len(counts), all_correct_groups=sum(n == args.group_size for n in counts),
                          all_wrong_groups=sum(n == 0 for n in counts), zero_reward_std_groups=int((rewards.std(1) == 0).sum().item()))
            append_json(args.output / 'rollouts.jsonl', {'optimizer_step_before_update': update,
                'rollout_id': rollout, 'planned_reuse_iterations': args.num_iterations,
                'source_indices': [d[0] for d in schedule[rollout]], 'source_epochs': [d[1] for d in schedule[rollout]],
                'unique_sources_this_rollout': len({d[0] for d in schedule[rollout]}), 'cumulative_unique_sources': len(seen),
                'correct_per_group': counts, 'all_correct_groups': sum(n == args.group_size for n in counts),
                'all_wrong_groups': sum(n == 0 for n in counts), 'mixed_correctness_groups': sum(0 < n < args.group_size for n in counts),
                'zero_reward_std_groups': int((rewards.std(1) == 0).sum().item()),
                'mean_reward': float(rewards.mean()), 'valid_completions': sum(x['valid'] for x in pending['scored']),
                'generated_completion_tokens': generated_tokens, 'totals': dict(totals)})
            return result

    class EvidenceCallback(TrainerCallback):
        def on_pre_optimizer_step(self, _args, state, control, model=None, optimizer=None, **kwargs):
            trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
            require({id(p) for group in optimizer.param_groups for p in group['params']} == trainable_ids,
                    'Optimizer parameters differ from allowed trainable LoRA parameters')
            grads = [(n, p.grad) for n, p in model.named_parameters() if p.grad is not None]
            require(bool(grads), 'No adapter gradient tensors produced')
            require(all('.lora_A.' in n or '.lora_B.' in n for n, _ in grads), 'Frozen base received a gradient')
            require(all(bool(torch.isfinite(g).all()) for _, g in grads), 'Nonfinite gradient')
            require(all(p.grad is None and not p.requires_grad for p in reference.parameters()), 'Reference received gradients')
            step = state.global_step
            first = update_monitor.before(optimizer, kwargs['lr_scheduler'], [(n,p) for n,p in model.named_parameters() if p.requires_grad], step, args.output)
            if first is not None:
                first.update(train_sha256=TRAIN_SHA256, source_schedule_sha256=plan['source_schedule_sha256'],
                             raw_completions_prefix_sha256=digest(args.output / 'raw_completions.jsonl'),
                             token_ratios_prefix_sha256=digest(args.output / 'token_ratios.jsonl'),
                             native_completions_already_generated=totals['generated_completions'],
                             native_completion_tokens_already_generated=totals['generated_completion_tokens'])
                write_json(args.output / 'first_step_calibration.json', first)
            rollout = step // args.num_iterations
            require(used_by_step[step] == Counter(range(rollout * 128, (rollout + 1) * 128)),
                    'Optimizer step did not consume every cached completion exactly once')
            summary = ratio_by_step[step]
            require(summary['microbatches'] == 16 and summary['tokens'] > 0, 'Optimizer microbatch/token accounting mismatch')
            append_json(args.output / 'ratio_steps.jsonl', {'optimizer_step_before_update': step,
                'rollout_id': rollout, 'reuse_iteration': step % args.num_iterations,
                **summary, 'ratio_mean': summary['ratio_sum'] / summary['tokens'],
                'clip_low_fraction': summary['low_clipped_tokens'] / summary['tokens'],
                'clip_high_fraction': summary['high_clipped_tokens'] / summary['tokens'],
                'kl_mean': summary['kl_sum'] / summary['tokens']})
            append_json(args.output / 'gradients.jsonl', {'optimizer_step_before_update': state.global_step,
                'rollout_id': rollout, 'reuse_iteration': step % args.num_iterations,
                'gradient_tensors': len(grads), 'gradient_l2': math.sqrt(sum(float(g.float().square().sum()) for _, g in grads)),
                'gradient_measurement': 'after Trainer gradient clipping; not the unclipped gradient norm',
                'learning_rates': [float(group['lr']) for group in optimizer.param_groups],
                'base_frozen': True, 'reference_frozen': True})

        def on_step_end(self, _args, state, control, **kwargs):
            require(state.global_step == totals['optimizer_steps'] + 1, 'Optimizer update counter mismatch')
            totals.update(optimizer_steps=1)
            receipt = update_monitor.after(kwargs['optimizer'], kwargs['lr_scheduler'], [(n,p) for n,p in model.named_parameters() if p.requires_grad], state.global_step)
            append_json(args.output / 'optimizer_steps.jsonl', receipt)

        def on_log(self, _args, state, control, logs=None, **kwargs):
            append_json(args.output / 'training_log.jsonl', {'step': state.global_step, **(logs or {})})

        def on_save(self, _args, state, control, **kwargs):
            checkpoint = args.output / f'checkpoint-{state.global_step}'
            receipt = optimizer_receipt(kwargs['optimizer'], [(n,p) for n,p in model.named_parameters() if p.requires_grad], args.arm, state.global_step, full=True)
            receipt.update(initial_lr=update_monitor.initial_lr,scheduler_last_epoch=unwrap_scheduler(kwargs['lr_scheduler']).last_epoch)
            write_json(checkpoint / 'optimizer_state_receipt.json', receipt)
            write_json(args.output / f'checkpoint-{state.global_step}' / 'experiment_metadata.json',
                       {'plan_sha256': digest(args.output / 'plan.json'), 'driver_sha256': digest(__file__),
                        'completed_steps': state.global_step, 'scope_sha256': SCOPE_SHA256,
                        'arm':args.arm, 'actual_initial_lr':update_monitor.initial_lr, 'optimizer_state_inherited':False,
                        'optimizer_sha256':digest(checkpoint / 'optimizer.pt'),
                        'optimizer_state_receipt_sha256':digest(checkpoint / 'optimizer_state_receipt.json'),
                        'optimizer_steps_prefix_sha256':digest(args.output / 'optimizer_steps.jsonl'),
                        'first_step_calibration_sha256':digest(args.output / 'first_step_calibration.json'),
                        'first_step_inputs_sha256':digest(args.output / 'first_step_inputs.safetensors'),
                        'phase': args.adapter_audit['phase'], 'adapter_spec_sha256': args.adapter_audit['adapter_spec_sha256'],
                        'trainable_parameters': EXPECTED_PARAMETERS, 'all_learned_parameters': EXPECTED_PARAMETERS, 'all_lora_tensors': EXPECTED_TENSORS,
                        'fresh_rollouts': totals['fresh_rollouts'], 'num_iterations': args.num_iterations,
                        'source_unique_count': len(seen), 'source_groups': totals['source_groups'],
                        'training_data_sha256': TRAIN_SHA256, 'prompt': prompt, 'generation_totals': dict(totals),
                        'raw_completions_sha256_at_checkpoint': digest(args.output / 'raw_completions.jsonl'),
                        'token_ratios_sha256_at_checkpoint': digest(args.output / 'token_ratios.jsonl')})

    bf16 = torch.cuda.get_device_capability()[0] >= 8
    config = GRPOConfig(output_dir=str(args.output), max_steps=args.steps,
        per_device_train_batch_size=MICRO_BATCH, gradient_accumulation_steps=ACCUMULATION,
        generation_batch_size=COMPLETIONS_PER_UPDATE, num_generations=args.group_size,
        max_prompt_length=128, max_completion_length=MAX_COMPLETION, mask_truncated_completions=False,
        learning_rate=args.lr, beta=args.beta, temperature=args.temperature, top_p=1.0, top_k=None,
        repetition_penalty=1.0, loss_type=args.loss_type, scale_rewards=args.scale_rewards, num_iterations=args.num_iterations,
        epsilon=args.epsilon, epsilon_high=args.epsilon_high,
        fp16=not bf16, bf16=bf16, gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={'use_reentrant': False}, use_vllm=False, use_liger_loss=False,
        disable_dropout=True, logging_steps=1, save_strategy='steps', save_steps=args.save_steps,
        report_to='none', remove_unused_columns=False, seed=args.seed, data_seed=args.seed,
        warmup_ratio=0.0, lr_scheduler_type='linear', weight_decay=0.0, max_grad_norm=1.0,
        dataloader_num_workers=0, dataloader_pin_memory=True, dataloader_drop_last=False,
        sync_ref_model=False, disable_tqdm=True)
    write_json(args.output / 'grpo_config.json', config.to_dict())
    trainer = CoverageTrainer(model=model, args=config, processing_class=tokenizer,
                              reward_funcs=reasoning_reward, train_dataset=dataset, callbacks=[EvidenceCallback()])
    require(trainer.accelerator.num_processes == 1, 'Only one process is supported')
    require(bf16 and trainer.accelerator.scaler is None, 'Actual FP32-gradient optimizer calibration requires BF16 with no GradScaler')
    trainer.ref_model = trainer.accelerator.prepare_model(reference, evaluation_mode=True)
    manifest.update(status='training', actual_generation_config=trainer.generation_config.to_dict())
    write_json(args.output / 'manifest.json', manifest)
    # Model and reference initialization must not consume the rollout RNG stream.
    set_seed(args.seed)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    try:
        trainer.train()
        require(trainer.state.global_step == totals['optimizer_steps'] == args.steps
                and totals['fresh_rollouts'] == rollout_count, 'Training did not complete the scheduled optimizer/rollout counts')
        require(totals['completion_loss_uses'] == args.steps * 128
                and totals['completion_token_loss_uses'] == totals['generated_completion_tokens'] * args.num_iterations,
                'Cached completion reuse did not match declared iteration budget')
        require(seen == coverage, 'Actual source exposure differs from the complete planned schedule')
        require(adapter_tensor_hash(reference) == reference_hash, 'Frozen reference adapter changed')
        final_reference_full = model_tensor_hashes(reference)
        final_policy_full = model_tensor_hashes(trainer.model)
        require(final_reference_full == initial_reference_full, 'Frozen full reference changed')
        require(final_policy_full['sha256']['base'] == initial_policy_full['sha256']['base'], 'Frozen policy base changed')
        require(update_monitor.completed == args.steps and update_monitor.pending is None, 'Actual optimizer updates incomplete')
        final_optimizer = optimizer_receipt(trainer.optimizer, [(n,p) for n,p in model.named_parameters() if p.requires_grad], args.arm, args.steps, full=True)
        write_json(args.output / 'final_optimizer_state.json', final_optimizer)
        final_audit = audit_policy(trainer.model)
        verify_runtime_parameters(final_audit)
        final_adapter = args.output / 'adapter'
        trainer.save_model(str(final_adapter))
        tokenizer.save_pretrained(final_adapter)
        manifest.update(status='completed', completed_steps=trainer.state.global_step,
            actual_unique_sources=len(seen), complete_source_epochs=totals['source_groups'] // len(rows),
            source_multiplicity_unit='fresh rollout source groups; multiply by num_iterations for optimizer uses',
            source_multiplicity={str(k): v for k, v in sorted(seen.items())}, totals=dict(totals),
            final_parameter_audit=final_audit, final_adapter_tensor_sha256=adapter_tensor_hash(trainer.model),
            reference_unchanged=True, frozen_base_unchanged=True, final_policy_full_hashes=final_policy_full,
            final_reference_full_hashes=final_reference_full, actual_initial_lr=update_monitor.initial_lr,
            calibration_counterfactual_steps=1 if args.arm=='sgd_matched' else 0,
            extra_model_forwards_for_calibration=0, training_seconds=time.perf_counter() - started,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            final_adapter_files_sha256={n: digest(final_adapter / n) for n in ['adapter_config.json', 'adapter_model.safetensors']})
        write_json(final_adapter / 'experiment_metadata.json', {'completed_steps': args.steps,
                   'train_sha256': TRAIN_SHA256, 'source_unique_count': len(seen), 'prompt': prompt,
                   'trainable_parameters': final_audit['trainable_parameters'], 'method': plan['method'],
                   'scope_sha256': SCOPE_SHA256, 'phase': args.adapter_audit['phase'],
                   'adapter_spec_sha256': args.adapter_audit['adapter_spec_sha256'],
                   'all_learned_parameters': EXPECTED_PARAMETERS, 'all_lora_tensors': EXPECTED_TENSORS})
    except Exception as error:
        manifest.update(status='failed', error_type=type(error).__name__, error=str(error), totals=dict(totals),
                        actual_unique_sources=len(seen), training_seconds=time.perf_counter() - started)
        raise
    finally:
        manifest['evidence_sha256'] = {name: digest(args.output / name) for name in
            ('plan.json', 'raw_completions.jsonl', 'token_ratios.jsonl', 'ratio_steps.jsonl',
             'rollouts.jsonl', 'gradients.jsonl', 'training_log.jsonl', 'optimizer_initialization.json',
             'scheduler_initialization.json', 'first_step_inputs.safetensors', 'first_step_calibration.json',
             'optimizer_steps.jsonl', 'final_optimizer_state.json') if (args.output / name).is_file()}
        write_json(args.output / 'manifest.json', manifest)
    print(json.dumps({'status': manifest['status'], 'output': str(args.output), 'updates': args.steps,
                      'unique_sources': len(seen), 'trainable_parameters': policy_audit['trainable_parameters']}), flush=True)


if __name__ == '__main__':
    main()
