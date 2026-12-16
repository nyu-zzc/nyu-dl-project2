# Arithmetic reasoning with Qwen2.5-0.5B-Instruct

Zicheng Zhou · NYU Tandon · Deep Learning · Fall 2026

The step 50 GRPO checkpoint answered **299 of 300** validation questions correctly. The last SFT round got 298 right. Both models used the same six examples. The one remaining error came from the first partial product in `57 × 79`.

Open [results.ipynb](results.ipynb) to see the reward curve, inspect the missed question and count the LoRA parameters directly from the weights. The notebook runs on CPU with the files in `results/` and `adapter/`. [report.pdf](report.pdf) covers the experiments. [report_zh.pdf](report_zh.pdf) is the Chinese translation.

| Validation run | Easy | Medium | Hard | Overall |
| --- | ---: | ---: | ---: | ---: |
| Starter prompt, frozen | 95 | 41 | 3 | 139/300 |
| Starter GRPO, step 150 | 95 | 45 | 3 | 143/300 |
| Six examples, frozen | 100 | 100 | 58 | 258/300 |
| SFT round 3 | 100 | 100 | 98 | 298/300 |
| GRPO, step 50 | 100 | 100 | 99 | 299/300 |

Each difficulty has 100 questions. [checkpoints.csv](results/checkpoints.csv) lists every validation run with the six-example prompt.

## Setup

I used Python 3.12.10 and an RTX 5070 Ti. Run the commands below from the project root in a fresh environment. Training and prediction use CUDA with BF16. Put the original course files `train.csv`, `validation.csv` and `test.csv` in `data/`. Keep the CSVs in their original encoding and row order.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python model/download.py base
```

The download script checks the seven files against [the pinned revision](model/project/base_snapshot_manifest.json). For an existing snapshot, run `python model/download.py base --check`.

## Reproduce the predictions

```sh
python predict.py --model base --adapter adapter --data data/validation.csv --output validation_run
python predict.py --model base --adapter adapter --data data/test.csv --output test_run
```

Use a new output directory for each run. The validation counts are in `validation_run/metrics.json`. Compare `test_run/predictions.csv` with [submission.csv](submission.csv), which contains the 600 test predictions. The [original inference script](https://github.com/nyu-zzc/nyu-dl-project2/blob/7ee0092a7e3ec76422f3f06f09585c83ecabb625/predict.py) is pinned to the submission commit.

For a new CSV, supply unique `id` values and an `expression` column. Only the expression enters the prompt. The model generates one greedy completion per row, with a limit of 128 new tokens. The course parser expects a single `FINAL:` marker on the last nonempty line. Use `--dry-run` to check inputs and prompt lengths before loading the model.

## Train from the frozen base

```sh
python model/run_pipeline.py --model base --train data/train.csv --validation data/validation.csv --prompt model/prompt_local.json --runs runs --micro-batch 8 --execute
```

Omit `--execute` to print the commands for all 18 stages. The pipeline writes the checkpoints under `runs/` and records the best GRPO checkpoint in `model/selection.json`.

1. Sample eight completions per training question. The three collection rounds use seeds 43, 44 and 45, with temperatures 0.8, 1.0 and 1.0.
2. Pool correct traces across rounds and keep up to three distinct solutions per expression. Train a fresh adapter for four epochs each round. The next collection uses this adapter as its teacher.
3. Use eight more samples per question from SFT round 3 (seed 52) to estimate the success rate. GRPO samples questions most often near a 50% success rate. Each update uses eight questions and 16 completions per question.

SFT and GRPO use seed 42. The learning rates are 2e-4 and 2e-5, respectively. Across the 24 layers, the query, value and output projections use rank 4 and alpha 16. The feed-forward up and down projections use rank 2 and alpha 8. This gives **995,328 trainable parameters**.

## Course baselines

The course starter in `model/project/official/` loads the same local snapshot. It uses the starter prompt and a 64-token limit.

```sh
python model/project/official/baseline.py predict --data data/validation.csv --output runs/base.csv
python model/project/official/baseline.py train --data data/train.csv --output runs/starter --steps 150 --seed 42
python model/project/official/baseline.py predict --data data/validation.csv --adapter runs/starter/adapter --output runs/starter.csv
```

The self-distillation schedule, trace filters and GRPO sampling follow [Adhyayan Verma’s implementation](https://github.com/adhyayanverma/grpo-arithmetic-lora/tree/d759a3d99a7a93ccb38744dfc92651515af0e5f1). The six demonstrations come from model completions on the course training split. Their source records are in [demonstrations.jsonl](model/demonstrations.jsonl).
