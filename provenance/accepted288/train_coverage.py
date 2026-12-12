"""Train-only, coverage-preserving continuation GRPO for NYU DL Project 2.

The sampler consumes every official training row once before reshuffling. It
crosses source-epoch boundaries without dropping the tail. A finite schedule is
expanded to the exact TRL 0.18.1 buffered-generation contract (16 repeated input
batches per update, not 16 independently generated rollouts). No resume is
supported: --init-adapter starts a new optimizer and a new explicit schedule.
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
    def __init__(self, source_count, group_size, updates, seed, repeats=ACCUMULATION):
        require(repeats == ACCUMULATION, 'The supported buffered-generation contract has 16 repeats')
        self.schedule = source_schedule(source_count, group_size, updates, seed)
        self.group_size, self.repeats = group_size, repeats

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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--init-adapter', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--group-size', type=int, choices=[8, 16, 32], default=8)
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--beta', type=float, default=.02)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--loss-type', choices=['grpo', 'dr_grpo'], default='grpo')
    parser.add_argument('--scale-rewards', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--save-steps', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--gradient-checkpointing', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    require(args.steps > 0 and args.save_steps > 0 and args.threads > 0, 'Steps and threads must be positive')
    require(all(math.isfinite(x) for x in (args.lr, args.beta, args.temperature))
            and args.lr > 0 and args.beta >= 0 and args.temperature > 0, 'Invalid numeric hyperparameter')
    require(not args.output.exists(), 'Output already exists; choose a fresh run directory')
    require((args.init_adapter / 'adapter_model.safetensors').is_file(), 'Initial adapter weights missing')
    require((args.init_adapter / 'adapter_config.json').is_file(), 'Initial adapter config missing')
    return args


def main(argv=None):
    args = parse_args(argv)
    rows = load_train_rows(args.train)
    schedule = source_schedule(len(rows), args.group_size, args.steps, args.seed)
    source_draws = [draw for chunk in schedule for draw in chunk]
    coverage = Counter(draw[0] for draw in source_draws)
    plan = {'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            'train_sha256': TRAIN_SHA256, 'train_count': len(rows), 'source_groups': len(source_draws),
            'planned_unique_sources': len(coverage), 'planned_complete_source_epochs': len(source_draws) // len(rows),
            'groups_per_update': COMPLETIONS_PER_UPDATE // args.group_size,
            'completions_per_update': COMPLETIONS_PER_UPDATE, 'planned_completions': args.steps * COMPLETIONS_PER_UPDATE,
            'micro_batch': MICRO_BATCH, 'accumulation': ACCUMULATION,
            'sampler': 'independent shuffled source epochs without replacement; cross-boundary tails retained',
            'source_schedule_sha256': hashlib.sha256(json.dumps(schedule, separators=(',', ':')).encode()).hexdigest(),
            'source_schedule': schedule, 'reward_values': [0.0, .05, .25, 1.0],
            'validation_or_test_used_for_training': False, 'resume_supported': False,
            'method': 'pure GRPO, one new rollout per optimizer update; no SFT/replay/process labels'}
    if args.dry_run:
        print(json.dumps({k: v for k, v in plan.items() if k != 'source_schedule'}, indent=2))
        return

    import torch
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
    print(json.dumps({'status': 'initialization_audited', 'trainable_parameters': policy_audit['trainable_parameters'],
                      'base_weights_frozen': True, 'planned_unique_sources': len(coverage)}), flush=True)
    init_policy_hash = adapter_tensor_hash(model)
    reference_hash = adapter_tensor_hash(reference)
    require(init_policy_hash == reference_hash, 'Reference adapter differs from initialization')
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
                'initial_adapter_tensor_sha256': init_policy_hash, 'initial_reference_tensor_sha256': reference_hash,
                'initial_adapter_files_sha256': {n: digest(args.init_adapter / n) for n in ['adapter_config.json', 'adapter_model.safetensors']},
                'code_sha256': {n: digest(Path(__file__).parent / n) for n in
                               ['train_coverage.py', 'common.py', 'official/reward.py', 'snapshot_guard.py', 'base_snapshot_manifest.json']},
                'trl_trainer_sha256': digest(inspect.getfile(GRPOTrainer)),
                'software': {n: version(n) for n in ['torch', 'transformers', 'trl', 'peft', 'accelerate', 'datasets']},
                'python': platform.python_version(), 'gpu': torch.cuda.get_device_name(),
                'cuda_version': torch.version.cuda, 'max_completion_tokens': MAX_COMPLETION}
    write_json(args.output / 'manifest.json', manifest)
    dataset = Dataset.from_list([{'prompt': prompt_messages(row['expression'], 'short_eq'), 'answer': row['answer'],
                                 'source_index': i, 'source_id': row['id'], 'difficulty': row['difficulty']}
                                for i, row in enumerate(rows)])
    pending, seen, totals = {}, Counter(), Counter()

    def reasoning_reward(completions, answer, source_index, **kwargs):
        require('scored' not in pending, 'Unexpected multiple reward calls per rollout')
        texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
        require(len(texts) == len(answer) == len(source_index) == COMPLETIONS_PER_UPDATE, 'Reward batch mismatch')
        require(source_index == pending['source_indices'], 'Reward source ordering differs from generation')
        scored = [score_completion(t, int(a), parse_answer, INVALID) for t, a in zip(texts, answer)]
        native = kwargs['completion_ids']
        require(len(native) == len(texts), 'Native completion count mismatch')
        for position, (text, token_ids, label, source, score) in enumerate(zip(texts, native, answer, source_index, scored)):
            require(tokenizer.decode(token_ids, skip_special_tokens=True) == text, 'Native completion/text mismatch')
            append_json(args.output / 'raw_completions.jsonl', {
                'optimizer_step_before_update': totals['updates'], 'position': position,
                'source_index': source, 'source_id': rows[source]['id'],
                'expression': rows[source]['expression'], 'label': int(label),
                'completion_ids': token_ids, 'generated_text': text, **score})
        pending['scored'] = scored
        return [item['reward'] for item in scored]

    class CoverageTrainer(GRPOTrainer):
        def _get_train_sampler(self, dataset=None):
            require(self.accelerator.num_processes == 1, 'Only one training process is supported')
            return CoverageSampler(len(rows), args.group_size, args.steps, args.seed)

        def _generate_and_score_completions(self, inputs):
            require(self.model.training and len(inputs) == 128, 'Only fixed training rollout batches are allowed')
            require(self.num_iterations == 1 and self.args.steps_per_generation == self.args.gradient_accumulation_steps == 16,
                    'TRL generation-buffer contract changed')
            update = totals['updates']
            require(update < len(schedule) and update == self.state.global_step, 'Generation/update counter mismatch')
            expected = [draw[0] for draw in schedule[update] for _ in range(args.group_size)]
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
            counts = [sum(x['official_correct'] for x in pending['scored'][i:i + args.group_size])
                      for i in range(0, 128, args.group_size)]
            for source, epoch, offset in schedule[update]:
                seen[source] += 1
            generated_tokens = int(result['completion_mask'].sum().item())
            totals.update(updates=1, generated_completions=128, generated_completion_tokens=generated_tokens,
                          source_groups=len(counts), all_correct_groups=sum(n == args.group_size for n in counts),
                          all_wrong_groups=sum(n == 0 for n in counts), zero_reward_std_groups=int((rewards.std(1) == 0).sum().item()))
            append_json(args.output / 'rollouts.jsonl', {'optimizer_step_before_update': update,
                'source_indices': [d[0] for d in schedule[update]], 'source_epochs': [d[1] for d in schedule[update]],
                'unique_sources_this_update': len({d[0] for d in schedule[update]}), 'cumulative_unique_sources': len(seen),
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
            require(all('.lora_A.' in n or '.lora_B.' in n for n, _ in grads), 'Frozen base received a gradient')
            require(all(bool(torch.isfinite(g).all()) for _, g in grads), 'Nonfinite gradient')
            require(all(p.grad is None and not p.requires_grad for p in reference.parameters()), 'Reference received gradients')
            append_json(args.output / 'gradients.jsonl', {'optimizer_step_before_update': state.global_step,
                'gradient_tensors': len(grads), 'gradient_l2': math.sqrt(sum(float(g.float().square().sum()) for _, g in grads)),
                'gradient_measurement': 'after Trainer gradient clipping; not the unclipped gradient norm',
                'base_frozen': True, 'reference_frozen': True})

        def on_log(self, _args, state, control, logs=None, **kwargs):
            append_json(args.output / 'training_log.jsonl', {'step': state.global_step, **(logs or {})})

        def on_save(self, _args, state, control, **kwargs):
            write_json(args.output / f'checkpoint-{state.global_step}' / 'experiment_metadata.json',
                       {'plan_sha256': digest(args.output / 'plan.json'), 'driver_sha256': digest(__file__),
                        'completed_steps': state.global_step,
                        'source_unique_count': len(seen), 'source_groups': totals['source_groups'],
                        'training_data_sha256': TRAIN_SHA256, 'prompt': prompt, 'generation_totals': dict(totals)})

    bf16 = torch.cuda.get_device_capability()[0] >= 8
    config = GRPOConfig(output_dir=str(args.output), max_steps=args.steps,
        per_device_train_batch_size=MICRO_BATCH, gradient_accumulation_steps=ACCUMULATION,
        generation_batch_size=COMPLETIONS_PER_UPDATE, num_generations=args.group_size,
        max_prompt_length=128, max_completion_length=MAX_COMPLETION,
        learning_rate=args.lr, beta=args.beta, temperature=args.temperature, top_p=1.0, top_k=None,
        repetition_penalty=1.0, loss_type=args.loss_type, scale_rewards=args.scale_rewards, num_iterations=1,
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
    trainer.ref_model = trainer.accelerator.prepare_model(reference, evaluation_mode=True)
    manifest.update(status='training', actual_generation_config=trainer.generation_config.to_dict())
    write_json(args.output / 'manifest.json', manifest)
    # Model and reference initialization must not consume the rollout RNG stream.
    set_seed(args.seed)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    try:
        trainer.train()
        require(trainer.state.global_step == totals['updates'] == args.steps, 'Training did not complete the scheduled updates')
        require(seen == coverage, 'Actual source exposure differs from the complete planned schedule')
        require(adapter_tensor_hash(reference) == reference_hash, 'Frozen reference adapter changed')
        final_audit = audit_policy(trainer.model)
        final_adapter = args.output / 'adapter'
        trainer.save_model(str(final_adapter))
        tokenizer.save_pretrained(final_adapter)
        manifest.update(status='completed', completed_steps=trainer.state.global_step,
            actual_unique_sources=len(seen), complete_source_epochs=totals['source_groups'] // len(rows),
            source_multiplicity={str(k): v for k, v in sorted(seen.items())}, totals=dict(totals),
            final_parameter_audit=final_audit, final_adapter_tensor_sha256=adapter_tensor_hash(trainer.model),
            reference_unchanged=True, training_seconds=time.perf_counter() - started,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            final_adapter_files_sha256={n: digest(final_adapter / n) for n in ['adapter_config.json', 'adapter_model.safetensors']})
        write_json(final_adapter / 'experiment_metadata.json', {'completed_steps': args.steps,
                   'train_sha256': TRAIN_SHA256, 'source_unique_count': len(seen), 'prompt': prompt,
                   'trainable_parameters': final_audit['trainable_parameters'], 'method': plan['method']})
    except Exception as error:
        manifest.update(status='failed', error_type=type(error).__name__, error=str(error), totals=dict(totals),
                        actual_unique_sources=len(seen), training_seconds=time.perf_counter() - started)
        raise
    finally:
        write_json(args.output / 'manifest.json', manifest)
    print(json.dumps({'status': manifest['status'], 'output': str(args.output), 'updates': args.steps,
                      'unique_sources': len(seen), 'trainable_parameters': policy_audit['trainable_parameters']}), flush=True)


if __name__ == '__main__':
    main()
