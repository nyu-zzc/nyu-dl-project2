# Teaching a 0.5B model arithmetic with LoRA + GRPO

Deep Learning (Fall 2026), Project 2. A LoRA adapter with **995,328 trainable parameters** (cap: 1,000,000)
for the frozen `Qwen/Qwen2.5-0.5B-Instruct`, trained with a self-distilled SFT warm start followed by GRPO.

| Model (validation, 300 questions) | Overall | Easy | Medium | Hard |
|---|---|---|---|---|
| Frozen base, starter prompt | 46.33% | 94% | 42% | 3% |
| Supplied GRPO baseline (r=8 on q/v, 150 steps) | 48.00% | 97% | 44% | 3% |
| Frozen base, our prompt | 85.00% | 96% | 97% | 62% |
| GRPO only (no SFT warm start) | 95.67% | 100% | 100% | 87% |
| SFT warm start only (round 3) | 99.33% | 100% | 99% | 99% |
| **Final: SFT warm start + GRPO** | **99.67%** | 100% | 100% | 99% |

Kaggle public leaderboard: **0.98888**. All numbers above come from the executed notebook
[`project2_colab.ipynb`](project2_colab.ipynb) on one NVIDIA A100-SXM4-40GB (seed 42).

## Repository layout

| Path | What it is |
|---|---|
| `solution.py` | All training stages and the **exact inference script** (`predict`) |
| `reward.py` | Provided answer parser and starter reward, unchanged |
| `baseline.py` | Supplied starter script, unchanged (used for the baseline rows) |
| `project2_colab.ipynb` | Executed notebook: the whole pipeline with printed accuracies, parameter counts and plots |
| `adapter/` | **Final LoRA adapter checkpoint** (GRPO step 50, selected on validation) |
| `submission.csv` | **Final Kaggle submission** produced by that adapter |
| `results/` | Predictions and completions for every model, training logs, run statistics, sampled traces |
| `make_figures.py` | Redraws `results/training_reward.png` from the logs |
| `train.csv`, `validation.csv`, `test.csv` | Provided data |

## Setup

```bash
python -m pip install -r requirements.txt   # needs a CUDA build of PyTorch (tested: 2.7.1 cu126)
python reward.py                            # parser self-test
```

## Reproduce the submission from the checked-in adapter

```bash
python solution.py predict --adapter adapter --data validation.csv --output out/val.csv   # prints accuracy by difficulty
python solution.py predict --adapter adapter --data test.csv --output out/submission.csv
```

Inference is one greedy completion per question, at most 128 new tokens, the fixed prompt in
`solution.messages()` and the provided `parse_answer`. Nothing outside the model computes arithmetic.

Greedy decoding in half precision is not bit-identical across GPU models: re-running this adapter on an
RTX 3060 changed 1 of the 600 test predictions and 1 of the 300 validation predictions relative to the A100.

## Reproduce training

The simplest route is to run `project2_colab.ipynb` top to bottom on an A100 (about 75 minutes for the final
method, plus about 35 minutes for the baseline and the GRPO-only comparison). The same stages from a shell:

```bash
# Frozen model and supplied baseline
python baseline.py predict --data validation.csv --output out/starter_base_val.csv
python solution.py predict --data validation.csv --output out/base_val.csv
python baseline.py train --steps 150 --output out/starter_run
python baseline.py predict --adapter out/starter_run/adapter --data validation.csv --output out/starter_grpo_val.csv

# Three rounds of: sample the training questions, keep label-matching traces, SFT from the base model
python solution.py distill --output out/traces_r1.jsonl --samples 8 --batch 64 --seed 43 --temperature 0.8
python solution.py sft --traces out/traces_r1.jsonl --canonical --per-question 3 --epochs 4 --batch 32 --output out/sft1
python solution.py distill --adapter out/sft1/adapter --output out/traces_r2.jsonl --samples 8 --batch 64 --seed 44 --temperature 1.0
python solution.py sft --traces out/traces_r1.jsonl out/traces_r2.jsonl --canonical --per-question 3 --epochs 4 --batch 32 --output out/sft2
python solution.py distill --adapter out/sft2/adapter --output out/traces_r3.jsonl --samples 8 --batch 64 --seed 45 --temperature 1.0
python solution.py sft --traces out/traces_r1.jsonl out/traces_r2.jsonl out/traces_r3.jsonl --canonical --per-question 3 --epochs 4 --batch 32 --output out/sft3

# GRPO from the warm start, with questions weighted by sqrt(p(1-p))
python solution.py distill --adapter out/sft3/adapter --output out/traces_weights.jsonl --samples 8 --batch 64 --seed 52 --temperature 1.0
python solution.py grpo --init-adapter out/sft3/adapter --weights out/traces_weights.jsonl --output out/run \
    --steps 300 --generations 16 --groups 8 --micro 16 --lr 2e-5
python solution.py select --run out/run --extra out/sft3/adapter      # best greedy validation accuracy -> out/run/adapter

# Controlled variation: GRPO without the warm start
python solution.py grpo --output out/grpo_only --steps 300 --generations 16 --groups 8 --micro 16 --lr 1e-4
python solution.py select --run out/grpo_only
```

On a 6 GB GPU use `--batch 16` for `distill`/`sft` and `--generations 8 --groups 4 --micro 4` for `grpo`.

## Method in brief

- **Prompt.** A system instruction plus six static worked examples, one per expression shape, each written as
  one small step per line and ending in `FINAL: <integer>`. The prompt is identical for every question.
- **LoRA.** Rank 4 (alpha 16) on `q_proj`, `v_proj`, `o_proj` and rank 2 (alpha 8) on the MLP `up_proj`,
  `down_proj`, in all 24 layers: 24 x (18,432 + 23,040) = 995,328 parameters.
- **SFT warm start.** Sample completions for the training questions, keep those whose final answer equals the
  training label, filter them by format only, and fine-tune on them. Uses `train.csv` questions and answers only.
- **GRPO.** TRL `GRPOTrainer`, group size 16, 8 questions per step, 128 completion tokens, no KL penalty, reward
  1.0 / 0.1-0.3 by closeness / 0.0, questions sampled in proportion to sqrt(p(1-p)).
- **Checkpoint selection.** Greedy validation accuracy every 50 steps; validation is never trained on.

## Rules checklist

- Only `Qwen/Qwen2.5-0.5B-Instruct` and one LoRA adapter; base weights frozen; 995,328 trainable parameters.
- Training uses only `train.csv`. The trace filters (`CLEAN`, `canonical` in `solution.py`) check text format
  and operator order; they never evaluate arithmetic. Correctness comes from comparing the model's final
  answer with the provided training label.
- Validation is used for prompt choice and checkpoint selection only. Test answers come only from the adapted model.
- Inference: single greedy completion, 128 new tokens, fixed prompt and parser, no use of row id or difficulty.

## Acknowledgements

Built on the course starter kit, Hugging Face `transformers`, `peft` and `trl`.
