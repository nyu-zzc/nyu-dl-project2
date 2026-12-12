"""Train-only answer-conditioned own-teacher forward-KL warm start.

The student has the unchanged question-only short_eq prompt. An independently
loaded, permanently frozen accepted288 teacher sees the supplied TRAIN answer.
Current-student native completions provide contexts, not hard target labels.
All vocabulary probabilities contribute to forward KL. This is an adaptation
inspired by self-distillation, not a reproduction of OPSD/SDPO. GRPO is required.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import time

from train_coverage import (TRAIN_SHA256, load_train_rows, digest, require,
                            write_json, append_json, audit_policy,
                            adapter_tensor_hash, score_completion)
from official.reward import parse_answer, INVALID

METHOD = 'answer_conditioned_own_teacher_forward_kl_sft'
SCOPE_SHA = 'e83e1f0a5602334b70f9a0cecf2d7714eac164062d678710353e80fb02fbc47f'
ADAPTER_SHA = {
    'adapter_model.safetensors': '2765f6b64a513f66a26e070a0d44af84efd387d7cf06637f27464a6b6ffd7b1f',
    'adapter_config.json': '24d73f4d441572112012e19447d1799244cdeec1bb27d5a54da0d11976aadf55',
}
FEEDBACK = ('\nThe correct final answer for this training question is {answer}. '
            'Use this answer as feedback when choosing the calculation.')
DEPENDENCIES = ('train_privileged_sft.py', 'common.py', 'infer.py', 'train_coverage.py',
                'snapshot_guard.py', 'base_snapshot_manifest.json', 'official/reward.py')
SEED, BATCH, MICRO, STEPS, LR = 2101, 16, 2, 113, 1e-5
SAVES = (28, 56, 113)
EOS_IDS = [151645, 151643]
VOCAB_SIZE = 151936  # Pinned model output vocabulary; may exceed tokenizer vocabulary.


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def json_hash(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def source_hashes():
    return {name: digest(Path(__file__).parent / name) for name in DEPENDENCIES}


def source_schedule(count=1800):
    require(count == 1800, 'Only official1800 is supported')
    order = list(range(count))
    random.Random(SEED).shuffle(order)
    result = [order[i:i + BATCH] for i in range(0, count, BATCH)]
    require(len(result) == STEPS and len(result[-1]) == 8, 'Fixed source schedule')
    return result


def prompt_pair(tokenizer, row):
    from common import prompt_messages, render_prompt
    require(type(row['answer']) is int and row['id'].startswith('train_'), 'Provided TRAIN integer required')
    student = render_prompt(tokenizer, row['expression'], 'short_eq')
    teacher_messages = prompt_messages(row['expression'], 'short_eq')
    require(len(teacher_messages) == 1 and teacher_messages[0]['role'] == 'user', 'Fixed short_eq message')
    teacher_messages[0]['content'] += FEEDBACK.format(answer=row['answer'])
    teacher = tokenizer.apply_chat_template(teacher_messages, tokenize=False, add_generation_prompt=True)
    s_ids = tokenizer.encode(student, add_special_tokens=False)
    t_ids = tokenizer.encode(teacher, add_special_tokens=False)
    require(0 < len(s_ids) <= 128 and len(s_ids) < len(t_ids) <= 256, 'Prompt token bound')
    return {'student_prompt_ids': s_ids, 'teacher_prompt_ids': t_ids,
            'student_prompt_ids_sha256': json_hash(s_ids), 'teacher_prompt_ids_sha256': json_hash(t_ids)}


def trim_native(ids, eos_ids=EOS_IDS, vocab_size=VOCAB_SIZE, cap=128):
    require(isinstance(ids, list) and 1 <= len(ids) <= cap
            and all(type(t) is int and 0 <= t < vocab_size for t in ids), 'Native output IDs outside model vocabulary/cap')
    for j, token in enumerate(ids):
        if token in eos_ids:
            return ids[:j + 1], True
    require(len(ids) == cap, 'Nonterminated native completion must reach128')
    return ids, False


def pad_prompts(examples, pad_id, device='cpu'):
    import torch
    width = max(len(x['student_prompt_ids']) for x in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, example in enumerate(examples):
        n = len(example['student_prompt_ids'])
        ids[i, -n:] = torch.tensor(example['student_prompt_ids'], device=device)
        mask[i, -n:] = 1
    return {'input_ids': ids, 'attention_mask': mask}


def collate_context(examples, prompt_key, pad_id, device='cpu'):
    """Right padded teacher/student contexts; independent causal completion indices."""
    import torch
    require(prompt_key in ('student_prompt_ids', 'teacher_prompt_ids') and bool(examples), 'Unknown context')
    width = max(len(x[prompt_key]) + len(x['completion_ids']) for x in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    row_indices, positions, targets = [], [], []
    for i, example in enumerate(examples):
        prompt, completion = example[prompt_key], example['completion_ids']
        require(len(prompt) > 0 and len(completion) > 0, 'Empty prompt/completion')
        sequence = prompt + completion
        ids[i, :len(sequence)] = torch.tensor(sequence, device=device)
        attention[i, :len(sequence)] = 1
        row_indices.extend([i] * len(completion))
        positions.extend(range(len(prompt) - 1, len(sequence) - 1))
        targets.extend(completion)
    return ({'input_ids': ids, 'attention_mask': attention},
            (torch.tensor(row_indices, device=device), torch.tensor(positions, device=device)),
            torch.tensor(targets, device=device))


def forward_kl(student_logits, teacher_logits, targets):
    """Full-vocabulary q_teacher||p_student. No CE to the sampled target ID."""
    import torch
    import torch.nn.functional as F
    require(student_logits.ndim == teacher_logits.ndim == 2
            and student_logits.shape == teacher_logits.shape
            and targets.shape == (student_logits.shape[0],), 'KL aligned token/vocabulary shapes')
    # Disabling autocast here and converting only active logits avoids half-precision KL.
    logp = F.log_softmax(student_logits.float(), dim=-1)
    logq = F.log_softmax(teacher_logits.detach().float(), dim=-1)
    q = logq.exp()
    per_token = (q * (logq - logp)).sum(-1)
    with torch.no_grad():
        diagnostic = {'forward_kl': per_token.detach(),
                      'teacher_entropy': -(q * logq).sum(-1),
                      'student_entropy': -(logp.detach().exp() * logp.detach()).sum(-1),
                      'teacher_target_logp': logq.gather(1, targets[:, None]).squeeze(1),
                      'student_target_logp': logp.detach().gather(1, targets[:, None]).squeeze(1),
                      'teacher_top1_id': teacher_logits.detach().argmax(-1),
                      'student_top1_id': student_logits.detach().argmax(-1)}
    return per_token.sum(), diagnostic


def model_tensor_hashes(model):
    """Named actual parameter bytes, including dtype/shape; no model evaluations."""
    import torch
    hashes = {key: hashlib.sha256() for key in ('base', 'adapter', 'all')}
    counts = Counter()
    for name, p in model.named_parameters():
        kind = 'adapter' if '.lora_A.' in name or '.lora_B.' in name else 'base'
        header = json.dumps([name, str(p.dtype), list(p.shape)], separators=(',', ':')).encode()
        payload = p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        for key in (kind, 'all'):
            hashes[key].update(header)
            hashes[key].update(payload)
            counts[key] += p.numel()
    return {'sha256': {k: v.hexdigest() for k, v in hashes.items()}, 'parameters': dict(counts)}


def require_independent_models(student, teacher):
    require(not any(p.requires_grad for p in teacher.parameters()), 'Teacher must remain completely frozen')
    s_storage = {p.untyped_storage().data_ptr() for p in student.parameters()}
    t_storage = {p.untyped_storage().data_ptr() for p in teacher.parameters()}
    require(s_storage.isdisjoint(t_storage), 'Teacher and student share parameter storage')
    require(all(p.grad is None for p in teacher.parameters()), 'Teacher received a gradient')
    return {'independent_parameter_storage': True, 'teacher_all_parameters_frozen': True,
            'teacher_has_no_gradients': True, 'student_storage_count': len(s_storage), 'teacher_storage_count': len(t_storage)}


def verify_parameter_audit(audit):
    require(audit['trainable_parameters'] == audit['saved_adapter_parameters'] == 998400
            and len(audit['trainable_tensors']) == 288 and audit['base_weights_frozen'], 'Expected all998400/288 LoRA trainable')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'train', 'init-adapter', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    require(args.threads > 0 and not args.output.exists(), 'Positive threads and fresh output required')
    for name, expected in ADAPTER_SHA.items():
        require(digest(args.init_adapter / name) == expected, 'Only accepted288 initializer/teacher: ' + name)
    require(digest(Path(__file__).parent.parent / 'experiment_scope.json') == SCOPE_SHA, 'Frozen scope changed')
    return args


def main(argv=None):
    a = parse_args(argv)
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    import torch
    torch.set_num_threads(a.threads)
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from snapshot_guard import resolve_verified_model
    from common import (load_model, seed_everything, prompt_manifest, eos_token_ids,
                        MODEL_ID, MODEL_REVISION, MODEL_WEIGHTS_SHA256)
    # Hash allowlist is checked BEFORE any training CSV is parsed.
    rows = load_train_rows(a.train)
    base = Path(resolve_verified_model(a.model))
    require(read(base / 'config.json')['vocab_size'] == VOCAB_SIZE
            and read(base / 'generation_config.json')['eos_token_id'] == EOS_IDS, 'Pinned vocabulary/native dual EOS')
    saved = load_file(str(a.init_adapter / 'adapter_model.safetensors'), device='cpu')
    require(len(saved) == 288 and sum(t.numel() for t in saved.values()) == 998400
            and all('lora_A.weight' in k or 'lora_B.weight' in k for k in saved)
            and all(torch.isfinite(t).all().item() for t in saved.values()), 'Saved adapter budget/tensors')
    del saved
    tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples = [dict(source_index=i, source_id=r['id'], expression=r['expression'], provided_answer=r['answer'],
                     **prompt_pair(tokenizer, r)) for i, r in enumerate(rows)]
    schedule = source_schedule(len(rows))
    prompt = prompt_manifest('short_eq')
    code = source_hashes()
    plan = {'method': METHOD, 'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
            'scope_sha256': SCOPE_SHA, 'code_sha256': code, 'train_sha256': TRAIN_SHA256, 'train_count': 1800,
            'source_schedule': schedule, 'source_schedule_sha256': json_hash(schedule),
            'source_prompt_binding_sha256': json_hash(examples), 'student_prompt': prompt, 'teacher_feedback_template': FEEDBACK,
            'native_eos_token_ids': EOS_IDS, 'model_vocab_size': VOCAB_SIZE,
            'initializer_sha256': ADAPTER_SHA, 'teacher_initializer_sha256': ADAPTER_SHA,
            'seed': SEED, 'batch_size': BATCH, 'micro_batch': MICRO, 'total_updates': STEPS,
            'learning_rate': LR, 'save_steps': list(SAVES), 'last_batch': 8,
            'optimizer': {'name': 'AdamW', 'betas': [.9, .999], 'eps': 1e-8, 'weight_decay': 0., 'clip_norm': 1.},
            'loss': 'sum full-vocabulary q_teacher*(logq_teacher-logp_student) / all native completion tokens of effective batch',
            'student_native_target_ids_used_for_loss': False, 'native_ids_define_context_and_diagnostics_only': True,
            'teacher_is_independent_frozen_accepted288': True, 'no_external_teacher_or_process_truth': True,
            'provided_train_answers_only': True, 'validation_or_test_used_for_training': False,
            'subsequent_GRPO_required': True, 'resume_supported': False}
    if a.dry_run:
        print(json.dumps({k: v for k, v in plan.items() if k != 'source_schedule'}, indent=2))
        return
    require(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8, 'BF16-capable CUDA required')
    seed_everything(SEED)
    torch.set_num_threads(a.threads)
    student, tokenizer = load_model(str(base), adapter_path=str(a.init_adapter), trainable=True, cpu_threads=a.threads)
    teacher, teacher_tokenizer = load_model(str(base), adapter_path=str(a.init_adapter), trainable=False, cpu_threads=a.threads)
    teacher.eval()
    require(tokenizer.get_vocab() == teacher_tokenizer.get_vocab(), 'Teacher tokenizer mismatch')
    require(eos_token_ids(student, tokenizer) == eos_token_ids(teacher, teacher_tokenizer) == EOS_IDS, 'Native EOS changed')
    parameter_audit = audit_policy(student)
    verify_parameter_audit(parameter_audit)
    independent = require_independent_models(student, teacher)
    initial_student = model_tensor_hashes(student)
    initial_teacher = model_tensor_hashes(teacher)
    require(initial_student == initial_teacher, 'Independent teacher/student must begin as same model tensors')
    initial_adapter = adapter_tensor_hash(student)
    parameters = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LR, betas=(.9, .999), eps=1e-8, weight_decay=0.)
    device = next(student.parameters()).device
    student.config.use_cache = False
    teacher.config.use_cache = False
    a.output.mkdir(parents=True)
    write_json(a.output / 'plan.json', plan)
    write_json(a.output / 'prompt_template.json', prompt)
    plan_sha = digest(a.output / 'plan.json')
    manifest = {'status': 'training', 'method': METHOD, 'arguments': plan['arguments'],
                'scope_sha256': SCOPE_SHA, 'plan_sha256': plan_sha, 'code_sha256': code,
                'driver_sha256': code['train_privileged_sft.py'], 'train_sha256': TRAIN_SHA256,
                'prompt': prompt, 'teacher_feedback_template': FEEDBACK, 'native_eos_token_ids': EOS_IDS,
                'model_vocab_size': VOCAB_SIZE, 'parameter_audit': parameter_audit, 'teacher_independence': independent,
                'base_model_id': MODEL_ID, 'base_model_revision': MODEL_REVISION, 'base_weights_sha256': MODEL_WEIGHTS_SHA256,
                'initial_adapter_files_sha256': ADAPTER_SHA, 'teacher_adapter_files_sha256': ADAPTER_SHA,
                'initial_adapter_tensor_sha256': initial_adapter, 'initial_student_tensor_hashes': initial_student,
                'initial_teacher_tensor_hashes': initial_teacher, 'total_updates': STEPS, 'planned_total_steps': STEPS,
                'software': {p: version(p) for p in ('torch', 'transformers', 'peft')},
                'gpu': torch.cuda.get_device_name(), 'subsequent_GRPO_required': True,
                'evidence_limit': 'Per-token full-KL/entropy and argmax/logp summaries saved, not all151936 probability vectors; CPU can check identities and reductions, not independently recompute full KL from these summaries.'}
    write_json(a.output / 'manifest.json', manifest)
    started = time.perf_counter()
    completed = total_tokens = 0
    total_generation_ms = total_optimization_ms = 0.
    seen = Counter()
    files = ('native_rollouts.jsonl', 'token_diagnostics.jsonl', 'training_log.jsonl')

    def save(folder, step):
        require(audit_policy(student) == parameter_audit, 'Trainable parameter set changed')
        require_independent_models(student, teacher)
        folder.mkdir(parents=True, exist_ok=False)
        student.save_pretrained(str(folder), safe_serialization=True, save_embedding_layers=False)
        torch.save(optimizer.state_dict(), folder / 'optimizer.pt')
        write_json(folder / 'experiment_metadata.json', {
            'phase': 'sft_warm_start', 'method': METHOD, 'completed_steps': step, 'planned_total_steps': STEPS,
            'plan_sha256': plan_sha, 'scope_sha256': SCOPE_SHA, 'driver_sha256': code['train_privileged_sft.py'],
            'train_sha256': TRAIN_SHA256, 'prompt': prompt, 'trainable_parameters': 998400,
            'all_learned_parameters': 998400, 'all_lora_tensors': 288,
            'adapter_sha256': {name: digest(folder / name) for name in ADAPTER_SHA},
            'optimizer_sha256': digest(folder / 'optimizer.pt'), 'full_completion_tokens_seen': total_tokens,
            'sources_seen': len(seen), 'teacher_adapter_files_sha256': ADAPTER_SHA,
            'evidence_prefix_sha256': {name: digest(a.output / name) for name in files},
            'subsequent_GRPO_required': True})

    try:
        for step, indices in enumerate(schedule, 1):
            batch = [dict(examples[i]) for i in indices]
            student.eval()
            gen_start, gen_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            gen_start.record()
            generation_inputs = pad_prompts(batch, tokenizer.pad_token_id, device)
            width = generation_inputs['input_ids'].shape[1]
            with torch.inference_mode():
                generated = student.generate(**generation_inputs, do_sample=False, num_beams=1, num_return_sequences=1,
                    max_new_tokens=128, repetition_penalty=1., use_cache=True,
                    eos_token_id=EOS_IDS, pad_token_id=tokenizer.pad_token_id)
            require(generated.ndim == 2 and generated.shape[0] == len(batch)
                    and torch.equal(generated[:, :width], generation_inputs['input_ids']), 'Native generation prefix/batch mismatch')
            for example, ids in zip(batch, generated[:, width:].tolist()):
                completion, ended = trim_native(ids)
                example.update(completion_ids=completion, terminated_with_eos=ended)
            texts = tokenizer.batch_decode([x['completion_ids'] for x in batch], skip_special_tokens=True)
            rewards, correct, invalid, truncated = [], 0, 0, 0
            for example, text in zip(batch, texts):
                score = score_completion(text, example['provided_answer'], parse_answer, INVALID)
                rewards.append(score['reward'])
                correct += int(score['official_correct'])
                invalid += int(not score['valid'])
                truncated += int(not example['terminated_with_eos'])
                append_json(a.output / 'native_rollouts.jsonl', {
                    **example, 'step': step, 'generated_text': text, 'parsed_answer': parse_answer(text),
                    'completion_tokens_including_eos': len(example['completion_ids']),
                    'completion_ids_sha256': json_hash(example['completion_ids']),
                    'generated_text_sha256': hashlib.sha256(text.encode()).hexdigest(),
                    'training_reward_diagnostic': score, 'reward_used_in_objective': False,
                    'native_model': 'current_student_before_this_update', 'hard_target_ce_used': False})
            gen_end.record()
            gen_end.synchronize()
            generation_ms = gen_start.elapsed_time(gen_end)
            del generated, generation_inputs
            denominator = sum(len(x['completion_ids']) for x in batch)
            require(denominator > 0, 'No native completion tokens')
            lr = LR * (1 - (step - 1) / STEPS)
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            student.train()
            require(teacher.training is False, 'Teacher entered train mode')
            opt_start, opt_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            opt_start.record()
            numerator_value, scored_tokens = 0., 0
            for start in range(0, len(batch), MICRO):
                micro = batch[start:start + MICRO]
                ti, ta, tt = collate_context(micro, 'teacher_prompt_ids', tokenizer.pad_token_id, device)
                si, sa, st = collate_context(micro, 'student_prompt_ids', tokenizer.pad_token_id, device)
                require(torch.equal(st, tt), 'Teacher/student native target alignment failed')
                with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    teacher_output = teacher(**ti, use_cache=False)
                    teacher_logits = teacher_output.logits[ta]
                del teacher_output, ti, tt
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    student_output = student(**si, use_cache=False)
                    student_logits = student_output.logits[sa]
                require(student_logits.shape[1] == VOCAB_SIZE, 'Full model vocabulary required')
                numerator, diagnostic = forward_kl(student_logits, teacher_logits, st)
                require(torch.isfinite(numerator).item() and all(torch.isfinite(x).all().item() for x in diagnostic.values()), 'Nonfinite KL diagnostic')
                require(float(diagnostic['forward_kl'].min()) >= -1e-4, 'KL below FP32 roundoff tolerance')
                (numerator / denominator).backward()
                numerator_value += float(numerator.detach())
                scored_tokens += st.numel()
                cpu_diagnostic = {key: value.detach().cpu().tolist() for key, value in diagnostic.items()}
                cursor = 0
                for example in micro:
                    n = len(example['completion_ids'])
                    append_json(a.output / 'token_diagnostics.jsonl', {
                        'step': step, 'source_index': example['source_index'], 'source_id': example['source_id'],
                        'completion_ids_sha256': json_hash(example['completion_ids']),
                        'token_count': n, **{key: value[cursor:cursor + n] for key, value in cpu_diagnostic.items()}})
                    cursor += n
                require(cursor == st.numel(), 'Per-token log alignment')
                del si, ta, sa, st, student_output, student_logits, teacher_logits, numerator, diagnostic
            require(scored_tokens == denominator, 'Effective-batch token denominator mismatch')
            grads = [(n, p.grad) for n, p in student.named_parameters() if p.grad is not None]
            require(len(grads) == 288 and all('.lora_A.' in n or '.lora_B.' in n for n, _ in grads), 'Base or missing LoRA gradient')
            require(all(torch.isfinite(g).all().item() for _, g in grads), 'Nonfinite gradient')
            require_independent_models(student, teacher)
            require({id(p) for group in optimizer.param_groups for p in group['params']} == {id(p) for p in parameters}, 'Optimizer coverage changed')
            norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.))
            require(math.isfinite(norm), 'Nonfinite gradient norm')
            optimizer.step()
            opt_end.record()
            opt_end.synchronize()
            optimization_ms = opt_start.elapsed_time(opt_end)
            completed = step
            total_tokens += denominator
            total_generation_ms += generation_ms
            total_optimization_ms += optimization_ms
            seen.update(x['source_id'] for x in batch)
            record = {'step': step, 'source_indices': indices, 'source_ids': [x['source_id'] for x in batch],
                      'examples': len(batch), 'full_denominator_tokens': denominator, 'scored_tokens': scored_tokens,
                      'forward_kl_sum': numerator_value, 'loss_full_denominator': numerator_value / denominator,
                      'learning_rate': lr, 'unclipped_gradient_norm': norm, 'gradient_tensors': len(grads),
                      'all_lora_trainable': True, 'base_frozen': True, 'teacher_frozen_no_grad': True,
                      'optimizer_step_executed': True, 'native_correct': correct, 'native_invalid': invalid,
                      'native_truncated': truncated, 'mean_training_reward_diagnostic': sum(rewards) / len(rewards),
                      'reward_used_in_objective': False, 'total_completion_tokens': total_tokens,
                      'unique_train_sources_seen': len(seen), 'generation_cuda_interval_ms': generation_ms,
                      'optimization_cuda_interval_ms': optimization_ms}
            append_json(a.output / 'training_log.jsonl', record)
            print(json.dumps({k: v for k, v in record.items() if k not in ('source_ids', 'source_indices')}), flush=True)
            if step in SAVES:
                save(a.output / f'checkpoint-{step}', step)
        require(sum(seen.values()) == len(seen) == 1800 and set(seen.values()) == {1}, 'Each original TRAIN source must appear exactly once')
        final_student = model_tensor_hashes(student)
        final_teacher = model_tensor_hashes(teacher)
        require(final_teacher == initial_teacher, 'Frozen teacher tensors changed')
        require(final_student['sha256']['base'] == initial_student['sha256']['base'], 'Frozen student base tensors changed')
        save(a.output / 'adapter', completed)
        require(source_hashes() == code, 'Source changed during training')
        manifest.update(status='completed', completed_steps=completed, unique_sources_seen=len(seen),
                        actual_source_multiplicity=dict(sorted(seen.items())), full_completion_tokens=total_tokens,
                        final_student_tensor_hashes=final_student, final_teacher_tensor_hashes=final_teacher,
                        frozen_teacher_unchanged=True, frozen_base_unchanged=True,
                        final_parameter_audit=audit_policy(student), final_adapter_tensor_sha256=adapter_tensor_hash(student),
                        final_adapter_files_sha256={n: digest(a.output / 'adapter' / n) for n in ADAPTER_SHA})
    except Exception as error:
        manifest.update(status='failed', error=str(error), completed_steps=completed)
        raise
    finally:
        manifest.update(training_seconds=time.perf_counter() - started,
                        generation_cuda_interval_ms=total_generation_ms, optimization_cuda_interval_ms=total_optimization_ms,
                        cuda_interval_timing_note='CUDA event intervals can include host submission/evidence-write gaps; not pure kernel FLOPs/time.')
        manifest['evidence_sha256'] = {name: digest(a.output / name) for name in ('plan.json', 'prompt_template.json', *files) if (a.output / name).is_file()}
        write_json(a.output / 'manifest.json', manifest)
    print(json.dumps({'status': 'completed', 'method': METHOD, 'steps': completed, 'output': str(a.output)}), flush=True)


if __name__ == '__main__':
    main()
