"""LoRA + GRPO arithmetic solution for Qwen2.5-0.5B-Instruct (<= 1M trainable parameters).

Stages (each is a subcommand; every stage prints the numbers the report needs):
  predict  greedy inference, one completion per question, <= 128 new tokens (the exact inference script)
  distill  sample completions on train.csv and keep those whose FINAL answer matches the label
  sft      warm start: supervised fine-tuning on the model's own correct traces (train.csv only)
  grpo     GRPO with a shaped reward, larger groups and reward-variance question weighting
  select   greedy validation accuracy of every saved checkpoint; copies the best to <run>/adapter

The answer parser is the provided one (reward.py), unchanged. No arithmetic is computed at inference.
"""
import argparse, csv, json, math, random, shutil, time
from pathlib import Path
from reward import parse_answer, INVALID

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
CAP = 1_000_000
MAX_NEW = 128

# ----------------------------------------------------------------------------- prompt (fixed)
SYSTEM = ('You are a careful calculator. Follow the standard order of operations: brackets first, '
          'then multiplication, then addition and subtraction. Write one small step per line as '
          '"a op b = c". Split a hard multiplication into tens and ones. '
          'End with a separate line "FINAL: " followed by the integer answer and nothing else.')
# Static worked examples, one per expression shape. They are part of the fixed prompt for every
# question; they do not depend on the row id or the difficulty label.
SHOTS = [
    ('57 + 68', '57 + 68 = 125\nFINAL: 125'),
    ('93 - 48', '93 - 48 = 45\nFINAL: 45'),
    ('76 * 7', '70 * 7 = 490\n6 * 7 = 42\n490 + 42 = 532\nFINAL: 532'),
    ('34 + 6 * 7', '6 * 7 = 42\n34 + 42 = 76\nFINAL: 76'),
    ('(81 - 27) * 6', '81 - 27 = 54\n50 * 6 = 300\n4 * 6 = 24\n300 + 24 = 324\nFINAL: 324'),
    ('47 * 86 - 59', '47 * 80 = 3760\n47 * 6 = 282\n3760 + 282 = 4042\n4042 - 59 = 3983\nFINAL: 3983'),
]

def messages(expression):
    msgs = [{'role': 'system', 'content': SYSTEM}]
    for q, a in SHOTS:
        msgs += [{'role': 'user', 'content': f'Calculate {q}'}, {'role': 'assistant', 'content': a}]
    return msgs + [{'role': 'user', 'content': f'Calculate {expression}'}]

# ----------------------------------------------------------------------------- reward
def shaped_reward(completions, answer, **kwargs):
    """1.0 correct; 0.1-0.3 for a well-formed wrong answer (closer is better); 0.0 if unparseable.

    The closeness term gives groups with no correct sample a non-zero reward spread, so they still
    produce a gradient. It only compares the final integer with the provided training label.
    """
    out = []
    for c, a in zip(completions, answer):
        text = c[0]['content'] if isinstance(c, list) else c
        pred, a = parse_answer(text), int(a)
        if pred == a: out.append(1.0)
        elif pred == INVALID: out.append(0.0)
        else: out.append(0.1 + 0.2 * max(0.0, 1.0 - abs(pred - a) / max(abs(a), 1)))
    return out

def starter_reward(completions, answer, **kwargs):
    from reward import arithmetic_reward
    return arithmetic_reward(completions, answer)

# ----------------------------------------------------------------------------- model helpers
def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available(): raise RuntimeError('Select a GPU runtime.')
    bf16 = torch.cuda.get_device_capability()[0] >= 8      # T4/V100 need FP16
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16 if bf16 else torch.float16, attn_implementation='sdpa').to('cuda')
    return model, tok, bf16

LORA_PRESETS = {
    # attention r=4 + MLP r=2 in all 24 layers: 995,328 parameters
    'mixed': dict(r=4, lora_alpha=16, target_modules=['q_proj', 'v_proj', 'o_proj', 'up_proj', 'down_proj'],
                  rank_pattern={'up_proj': 2, 'down_proj': 2}, alpha_pattern={'up_proj': 8, 'down_proj': 8}),
    # controlled variation: same budget on query/value only, r=14: 946,176 parameters
    'qv14': dict(r=14, lora_alpha=28, target_modules=['q_proj', 'v_proj']),
    # starter configuration: 540,672 parameters
    'starter': dict(r=8, lora_alpha=16, target_modules=['q_proj', 'v_proj']),
}

def add_lora(model, preset, init_adapter=None):
    from peft import LoraConfig, PeftModel, get_peft_model
    if init_adapter:
        model = PeftModel.from_pretrained(model, str(init_adapter), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', lora_dropout=0.0, bias='none', **LORA_PRESETS[preset]))
    for p in model.parameters():                            # FP32 adapters, as in the starter
        if p.requires_grad: p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,} (cap {CAP:,})'); assert 0 < n <= CAP
    return model, n

def read_rows(path, limit=0):
    with open(path, newline='') as f: rows = list(csv.DictReader(f))
    return rows[:limit] if limit else rows

def chat(tok, expression):
    return tok.apply_chat_template(messages(expression), tokenize=False, add_generation_prompt=True)

def generate(model, tok, expressions, batch, **gen):
    """Returns one list of completions per expression (length 1 when greedy)."""
    import torch
    n = gen.get('num_return_sequences', 1); out = []
    for i in range(0, len(expressions), batch):
        inputs = tok([chat(tok, e) for e in expressions[i:i + batch]], padding=True,
                     add_special_tokens=False, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=MAX_NEW, pad_token_id=tok.pad_token_id, use_cache=True, **gen)
        texts = tok.batch_decode(ids[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        out += [texts[j:j + n] for j in range(0, len(texts), n)]
    return out

def accuracy_table(rows, preds):
    acc = {}
    for level in ('all', 'easy', 'medium', 'hard'):
        pairs = [(r, p) for r, p in zip(rows, preds) if level == 'all' or r['difficulty'] == level]
        if pairs:
            acc[level] = sum(int(r['answer']) == p for r, p in pairs) / len(pairs)
            print(f'{level}: {acc[level]:.2%} (n={len(pairs)})')
    return acc

def evaluate(model, tok, rows, batch):
    model.eval()
    texts = [t[0] for t in generate(model, tok, [r['expression'] for r in rows], batch, do_sample=False)]
    return texts, [parse_answer(t) for t in texts]

# ----------------------------------------------------------------------------- predict
def predict(a):
    from peft import PeftModel
    model, tok, _ = load_base()
    if a.adapter: model = PeftModel.from_pretrained(model, str(a.adapter))
    rows = read_rows(a.data, a.limit)
    texts, preds = evaluate(model, tok, rows, a.batch)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'answer']); w.writeheader()
        w.writerows({'id': r['id'], 'answer': p} for r, p in zip(rows, preds))
    a.output.with_suffix('.jsonl').write_text(''.join(
        json.dumps({'id': r['id'], 'expression': r['expression'], 'completion': t, 'prediction': p}) + '\n'
        for r, t, p in zip(rows, texts, preds)))
    if rows and 'answer' in rows[0]: accuracy_table(rows, preds)
    print(f'Saved {len(preds)} predictions to {a.output}')

# ----------------------------------------------------------------------------- distill
def distill(a):
    """Sample completions for the training questions; record which ones reach the labelled answer."""
    import torch
    from peft import PeftModel
    from transformers import set_seed
    set_seed(a.seed)
    model, tok, _ = load_base()
    if a.adapter: model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval()
    rows = read_rows(a.data, a.limit); start = time.monotonic()
    samples = generate(model, tok, [r['expression'] for r in rows], a.batch, do_sample=True,
                       temperature=a.temperature, top_p=1.0, top_k=None, num_return_sequences=a.samples)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    stats = {}
    with a.output.open('w') as f:
        for r, texts in zip(rows, samples):
            good = [t.strip() for t in texts if parse_answer(t) == int(r['answer'])]
            s = stats.setdefault(r['difficulty'], [0, 0, 0]); s[0] += len(good); s[1] += len(texts); s[2] += bool(good)
            f.write(json.dumps({'id': r['id'], 'expression': r['expression'], 'answer': int(r['answer']),
                                'difficulty': r['difficulty'], 'p': len(good) / len(texts),
                                'correct': sorted(set(good))}) + '\n')
    for d, (g, n, c) in sorted(stats.items()):
        print(f'{d}: sampled accuracy {g / n:.2%}, questions with at least one correct trace {c}/{n // a.samples}')
    print(f'Saved {a.output} in {time.monotonic() - start:.0f}s')

# Shape-only filter for SFT traces: lines of "a op b = c" then FINAL. It checks format, not arithmetic
# (correctness of the final answer was already established against the training label).
import re
CLEAN = re.compile(r'(\(?\d+\)? [-+*] \d+ = \d+\n)+FINAL: \d+')

def canonical(expression, trace):
    """Format-only check for 'NN * NN - NN': the trace must use the full procedure (two partial
    products, their sum, the subtraction) instead of multiplying two-digit numbers in one jump.
    It looks at the sequence of operators only; no arithmetic is evaluated."""
    m = re.fullmatch(r'(\d+) \* (\d+) - \d+', expression)
    if not m: return True
    ops = re.findall(r'^\S+ ([-+*]) ', trace, flags=re.M)
    if m.group(1).endswith('0') or m.group(2).endswith('0'): return ops in (['*', '-'], ['*', '*', '+', '-'])
    return ops == ['*', '*', '+', '-']

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

# ----------------------------------------------------------------------------- SFT warm start
def sft(a):
    """Cross-entropy on (prompt -> correct self-generated trace). Uses train.csv questions and labels only."""
    import torch
    from transformers import set_seed, get_cosine_schedule_with_warmup
    set_seed(a.seed); rng = random.Random(a.seed)
    pool = {}
    for path in a.traces:
        for rec in read_jsonl(path): pool.setdefault(rec['expression'], set()).update(t for t in rec['correct'] if a.keep_messy or (CLEAN.fullmatch(t) and (not a.canonical or canonical(rec['expression'], t))))
    pairs = []
    for expr, traces in sorted(pool.items()):
        traces = sorted(traces); rng.shuffle(traces)
        pairs += [(expr, t) for t in traces[:a.per_question]]
    print(f'SFT examples: {len(pairs)} from {sum(bool(v) for v in pool.values())} training questions')
    model, tok, bf16 = load_base()
    model, n = add_lora(model, a.lora)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); model.config.use_cache = False
    def encode(expr, trace):
        p = tok(chat(tok, expr), add_special_tokens=False)['input_ids']
        c = tok(trace + tok.eos_token, add_special_tokens=False)['input_ids']
        return p + c, [-100] * len(p) + c
    data = [encode(*x) for x in pairs]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total = math.ceil(len(data) / a.batch) * a.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total), total)
    scaler = torch.amp.GradScaler('cuda', enabled=not bf16)
    dtype = torch.bfloat16 if bf16 else torch.float16
    history = []; step = 0; start = time.monotonic(); torch.cuda.reset_peak_memory_stats(); model.train()
    for epoch in range(a.epochs):
        rng.shuffle(data)
        for i in range(0, len(data), a.batch):
            chunk = data[i:i + a.batch]; width = max(len(x) for x, _ in chunk)
            ids = torch.tensor([x + [tok.pad_token_id] * (width - len(x)) for x, _ in chunk], device='cuda')
            labels = torch.tensor([y + [-100] * (width - len(y)) for _, y in chunk], device='cuda')
            mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x, _ in chunk], device='cuda')
            with torch.autocast('cuda', dtype=dtype):
                # Project only the trace positions to the vocabulary: full-sequence logits for a
                # 400-token prompt do not fit on small GPUs.
                lm = model.get_base_model()
                hidden = lm.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
                keep = labels[:, 1:] != -100
                loss = torch.nn.functional.cross_entropy(lm.lm_head(hidden[keep]).float(), labels[:, 1:][keep])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            if step % 20 == 0 or step == total:
                history.append({'step': step, 'loss': loss.item()}); print(f'epoch {epoch + 1} step {step}/{total} loss {loss.item():.4f}')
    out = a.output; out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out / 'adapter')); tok.save_pretrained(str(out / 'adapter'))
    (out / 'history.json').write_text(json.dumps(history, indent=2))
    stats = {'stage': 'sft', 'trainable_parameters': n, 'examples': len(pairs), 'seconds': time.monotonic() - start,
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30, 'gpu': torch.cuda.get_device_name(), 'seed': a.seed}
    (out / 'stats.json').write_text(json.dumps(stats, indent=2)); print(stats)
    model.config.use_cache = True
    print('Validation accuracy after SFT only:'); rows = read_rows('validation.csv'); accuracy_table(rows, evaluate(model, tok, rows, 32)[1])

# ----------------------------------------------------------------------------- GRPO
def grpo(a):
    import torch
    from datasets import Dataset
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    set_seed(a.seed); rng = random.Random(a.seed)
    model, tok, bf16 = load_base()
    model, n = add_lora(model, a.lora, a.init_adapter)
    rows = read_rows(a.data)
    # Question weighting: a group whose completions all get the same reward has zero gradient, so
    # spend samples where the current policy is sometimes right and sometimes wrong (p near 0.5).
    weights = [1.0] * len(rows)
    if a.weights:
        p = {r['expression']: r['p'] for r in read_jsonl(a.weights)}
        weights = [max(a.weight_floor, math.sqrt(p.get(r['expression'], 0.5) * (1 - p.get(r['expression'], 0.5))) * 2) for r in rows]
    need = a.steps * a.groups
    order = rng.choices(range(len(rows)), weights=weights, k=need) if a.weights else [i % len(rows) for i in rng.sample(range(need), need)]
    by_level = {}
    for i in order: by_level[rows[i]['difficulty']] = by_level.get(rows[i]['difficulty'], 0) + 1
    print(f'GRPO question mix over {need} groups: {by_level}')
    ds = Dataset.from_list([{'prompt': messages(rows[i]['expression']), 'answer': int(rows[i]['answer'])} for i in order])
    total = a.groups * a.generations; assert total % a.micro == 0
    cfg = GRPOConfig(
        output_dir=str(a.output), max_steps=a.steps, per_device_train_batch_size=a.micro,
        gradient_accumulation_steps=total // a.micro, num_generations=a.generations,
        max_prompt_length=512, max_completion_length=MAX_NEW, learning_rate=a.lr, lr_scheduler_type='cosine',
        warmup_ratio=0.05, max_grad_norm=1.0, temperature=a.temperature, top_p=1.0, top_k=None, beta=a.beta,
        loss_type='grpo', num_iterations=1, fp16=not bf16, bf16=bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False}, use_vllm=False, logging_steps=5,
        save_strategy='steps', save_steps=a.save_steps, save_total_limit=None, report_to='none',
        remove_unused_columns=False, seed=a.seed)
    if hasattr(cfg, 'shuffle_dataset'): cfg.shuffle_dataset = False     # keep the weighted order
    reward = shaped_reward if a.reward == 'shaped' else starter_reward
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok, reward_funcs=reward, train_dataset=ds)
    start = time.monotonic(); torch.cuda.reset_peak_memory_stats()
    trainer.train()
    a.output.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(a.output / f'checkpoint-{a.steps}'))
    (a.output / 'history.json').write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = {'stage': 'grpo', 'trainable_parameters': n, 'seconds': time.monotonic() - start,
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30, 'gpu': torch.cuda.get_device_name(),
             'steps': a.steps, 'groups_per_step': a.groups, 'generations': a.generations, 'seed': a.seed,
             'lora': a.lora, 'reward': a.reward, 'init_adapter': str(a.init_adapter or '')}
    (a.output / 'stats.json').write_text(json.dumps(stats, indent=2)); print(stats)

# ----------------------------------------------------------------------------- checkpoint selection
def select(a):
    """Greedy validation accuracy for each checkpoint (model selection only; no training on validation)."""
    from peft import PeftModel
    base, tok, _ = load_base()
    rows = read_rows(a.data); results = []
    ckpts = sorted((p for p in a.run.glob('checkpoint-*') if (p / 'adapter_config.json').exists()), key=lambda p: int(p.name.split('-')[1]))
    for ck in ckpts + [Path(p) for p in a.extra]:
        model = PeftModel.from_pretrained(base, str(ck))
        print(f'--- {ck}'); acc = accuracy_table(rows, evaluate(model, tok, rows, a.batch)[1])
        results.append({'checkpoint': str(ck), **acc}); base = model.unload()
    best = max(results, key=lambda r: (r['all'], r.get('hard', 0)))
    print(f'Best: {best}')
    dest = a.run / 'adapter'
    if dest.exists(): shutil.rmtree(dest)
    shutil.copytree(best['checkpoint'], dest, ignore=shutil.ignore_patterns('optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'trainer_state.json', 'training_args.bin'))
    (a.run / 'selection.json').write_text(json.dumps({'best': best, 'all': results}, indent=2))

if __name__ == '__main__':
    P = Path; p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='mode', required=True)
    e = sub.add_parser('predict'); e.add_argument('--data', type=P, default=P('validation.csv')); e.add_argument('--adapter', type=P)
    e.add_argument('--output', type=P, default=P('predictions.csv')); e.add_argument('--batch', type=int, default=32); e.add_argument('--limit', type=int, default=0)
    d = sub.add_parser('distill'); d.add_argument('--data', type=P, default=P('train.csv')); d.add_argument('--adapter', type=P)
    d.add_argument('--output', type=P, default=P('traces.jsonl')); d.add_argument('--samples', type=int, default=8); d.add_argument('--temperature', type=float, default=0.8)
    d.add_argument('--batch', type=int, default=16); d.add_argument('--limit', type=int, default=0); d.add_argument('--seed', type=int, default=42)
    s = sub.add_parser('sft'); s.add_argument('--traces', type=P, nargs='+', required=True); s.add_argument('--output', type=P, default=P('sft'))
    s.add_argument('--lora', choices=LORA_PRESETS, default='mixed'); s.add_argument('--per-question', type=int, default=2); s.add_argument('--keep-messy', action='store_true'); s.add_argument('--canonical', action='store_true'); s.add_argument('--epochs', type=int, default=3)
    s.add_argument('--lr', type=float, default=2e-4); s.add_argument('--batch', type=int, default=16); s.add_argument('--seed', type=int, default=42)
    g = sub.add_parser('grpo'); g.add_argument('--data', type=P, default=P('train.csv')); g.add_argument('--output', type=P, default=P('run'))
    g.add_argument('--init-adapter', type=P); g.add_argument('--lora', choices=LORA_PRESETS, default='mixed'); g.add_argument('--weights', type=P)
    g.add_argument('--weight-floor', type=float, default=0.15); g.add_argument('--steps', type=int, default=300); g.add_argument('--groups', type=int, default=4)
    g.add_argument('--generations', type=int, default=8); g.add_argument('--micro', type=int, default=4); g.add_argument('--lr', type=float, default=2e-5)
    g.add_argument('--temperature', type=float, default=1.0); g.add_argument('--beta', type=float, default=0.0); g.add_argument('--reward', choices=['shaped', 'starter'], default='shaped')
    g.add_argument('--save-steps', type=int, default=50); g.add_argument('--seed', type=int, default=42)
    c = sub.add_parser('select'); c.add_argument('--run', type=P, default=P('run')); c.add_argument('--data', type=P, default=P('validation.csv'))
    c.add_argument('--extra', nargs='*', default=[]); c.add_argument('--batch', type=int, default=32)
    a = p.parse_args(); {'predict': predict, 'distill': distill, 'sft': sft, 'grpo': grpo, 'select': select}[a.mode](a)
