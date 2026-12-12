# Zicheng Zhou — Project2 final course upload

Public repository: https://github.com/nyu-zzc/nyu-dl-project2

## Files to submit

- Kaggle: upload **submission.csv** (600 rows; exactly id,answer). The separately exported neutral `_submission.csv` is byte-identical.
- Brightspace/course report: **report.pdf**,7pages including references. Use the current public repository URL above where requested.
- **executed_evidence.ipynb**: actually executed CPU summaries of saved training artifacts. It does not rerun GPU training.
- **model/**: selected GRPO checkpoint and exact inference/replay sources. Its child README correctly describes the original model-only archive as containing no submission CSV; this parent course package adds the verified CSV/report.
- **predict.py**: delivered general CSV inference entry; it uses the unchanged model/project helpers, supports teacher hidden questions, and was checked against all300 original native validation outputs before the600 pass.
- **report_source/**: evidence JSON, figures/source CSVs, builders, notebook, page renders and visual review.
- **final_test/**: original600 native output records, original CSV, metrics and inference manifest.

Selected checkpoint: GRPO50 of the completed300-update run. Development validation: **299/300 (99.67%)**, with995,328 saved LoRA parameters. This is not a Kaggle score. No new online score is inferred; any separately user-reported score belongs to its explicitly identified submission.

The CSV was copied unchanged from the original one-pass greedy inference output. All600 IDs/order match the official test and sample template; each answer equals the original official parser applied to that row's native generated text. Invalid outputs: 0. No answer computation, repair, ensemble or additional generation was performed by packaging.

## Environment and pinned base

Python3.12; actual GPU training used NVIDIA GeForce RTX 5070 Ti. Install PyTorch CUDA12.8 explicitly, then the other pinned libraries:

```sh
python -m pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen2.5-0.5B-Instruct', revision='7ae557604adf67be50417f59c2c2f167def9a775', local_dir='local_base')"
```

Base weights and official competition datasets are not bundled. The exact source snapshot guard must pass; downloading by the revision alone does not replace the file hashes.

## Verification and reproduction

The top FILE_SHA256.json binds every file except itself; the ZIP was reopened and each member hash verified. Preserve `.gitattributes` (`* -text`) when publishing through Git so Windows line-ending conversion does not invalidate original evidence.

```sh
python model/verify_package.py --verify model
python predict.py --model /path/to/local_base --prompt model/prompt_local.json --adapter model/checkpoints/checkpoint-50 --data /path/to/questions.csv --output /path/to/new-predictions
```

The delivered entry accepts any nonempty CSV with unique nonempty `id` and `expression` fields. Optional `answer` is used only for validation metrics; IDs and difficulty never enter the prompt. It preserves seed42/batch8/BF16/SDPA, greedy128, dual EOS, repetition penalty1.1 and the original official parser. No hidden-data hash allowlist applies to this new entry. The historical model/project/infer_fixed.py is retained unchanged for provenance; use root predict.py for fresh teacher questions.

To inspect the training replay plan, run `python run_pipeline.py --model /path/to/local_base --train /path/to/train.csv --validation /path/to/validation.csv --prompt prompt_local.json --runs /path/to/new-runs --micro-batch 8` from model/. Add `--execute` only when intentionally launching real GPU training. The relocated replay has not been GPU rerun during packaging. All three SFT rounds start fresh and use cumulative own-generated train-only trajectories; GRPO follows SFT3. Only completed GRPO checkpoints were eligible.

For the evidence notebook, open the root notebook from this directory; its fallback reads report_source/report_evidence.json and the matching saved figures. The builders operate on saved completed evidence and do not call a model. Original training raw/optimizer files omitted by the compact model archive remain in the experiment workspace; their original hashes and this limitation are retained in the child provenance.

The supplied submission is already generated; this assembler does not trigger another test run. Source-method attribution and Code/LLM assistance are disclosed in the report. Full intermediate process correctness is not implied by final-answer matching.
