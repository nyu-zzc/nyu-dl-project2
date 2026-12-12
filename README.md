# Project 2: reproducible 97% validation result

The supplied `adapter/` scored **291/300 (97.00%)** on the official validation split: easy 100/100, medium 99/100, hard 92/100, with no invalid outputs. A fresh saved-adapter inference run reproduced all saved native validation fields exactly. This is a development-validation result, not a claimed hidden Kaggle score; the same validation split was reused during development.

**Upload the existing `submission.csv` to Kaggle.** It contains the one recorded greedy prediction for each of the 600 test rows. The training replay and validation commands do not regenerate that submission; optional TA test inference is documented separately at the end. The final model, existing CSV, and inference code are preserved byte-for-byte.

The easiest first check is `python /path/to/repo/verify_upload.py`. This uses the Python standard library on CPU to verify the supplied package; it does not load a model or generate predictions.

## Contents

| Path | Purpose |
|---|---|
| `adapter/`, `submission.csv` | Selected post-GRPO adapter and existing upload file |
| `final_evidence/validation/` | Fresh 300-row validation metrics, native predictions, and inference manifest |
| `report.pdf`, `report_source/` | Method, ablations, reward curves, limitations, and report sources |
| `executed_results.ipynb` | Executed CPU inspection of saved real results; no live training cells |
| `project/` | Byte-identical final inference implementation and official parser |
| `initializers/` | Two own-project initializers: accepted288 and privileged-SFT checkpoint56 |
| `training/round13/`, `training/round17/` | Unmodified historical sources and scopes |
| `baseline/` | Original course baseline script, notebook, parser, README, and requirements |
| `training/portable_grpo/` | GRPO copy with an explicitly documented portable input gate |
| `scripts/` | Portable replay entrypoint and focused CPU checks |
| `provenance/` | Original manifests/audits, source diff, relocation map, and CPU preflight evidence |

The full ancestral experiment archive is retained separately; this compact repository does not reproduce every historical experiment from the base model. It provides a replay from the included own-project checkpoints and the original sources documenting their lineage. Official competition CSVs and the base model are not bundled.

`provenance/ancestry.json` binds the accepted288 initializer to the original Round6 uniform-control checkpoint16, its completed training manifest, selection, actual audit, fresh acceptance, and source snapshots. The original course baseline can separately be reproduced from its unchanged script with `python /path/to/repo/baseline/baseline.py train --data /path/to/official-data/train.csv --steps 150 --output /path/to/new-baseline`. Its original notebook and README are included as supplied; running all notebook cells also performs its original submission-generation stage, so use the explicit training command when only reproducing the baseline. That baseline is distinct from the selected97% model and was not rerun during packaging.

## Environment and fixed inputs

The recorded runtime was CPython 3.12.10 with PyTorch 2.8.0+cu128, Transformers 4.52.4, TRL 0.18.1, PEFT 0.15.2, and Accelerate 1.7.0. `requirements.lock.txt` records the observed package versions. Installation into a fresh environment has not been repeated for this package.

```bash
python -m pip install -r /path/to/repo/requirements.lock.txt
```

Supply a local `Qwen/Qwen2.5-0.5B-Instruct` snapshot at revision `7ae557604adf67be50417f59c2c2f167def9a775`. All required model/tokenizer files are verified against `project/base_snapshot_manifest.json`; replay runs offline and never substitutes another revision. The original safetensors contain BF16 base weights; LoRA parameters are FP32. The base is frozen and **all 998,400 saved LoRA parameters** are trainable, below the 1,000,000 limit.

Place unchanged official `train.csv` (1,800 rows) and `validation.csv` (300 rows) in a data directory. Whole-file SHA-256 checks reject substituted, reordered, or edited files. Only train rows enter optimization. Validation labels are read only by separate post-training evaluation processes. No external teacher, generated question, calculated intermediate target, validation label, or test label is used for training.

## Portable training replay

All paths are resolved from the script location or explicit arguments; invoke the following from any working directory. Replace the four paths with your local paths. The default is **CPU dry-run**: it verifies source hashes, the base snapshot, official training rows, adapter shapes, lineage, and the fixed recipe. It creates no requested output directory, performs no model forward pass, and does not use a GPU.

```bash
python /path/to/repo/scripts/reproduce_training.py --stage grpo --model /path/to/Qwen2.5-0.5B-Instruct --data-dir /path/to/official-data --output /path/to/new-grpo-replay
```

To explicitly perform real training, add `--execute` to that same command. A new output directory is mandatory. This runs 64 updates from the included exact SFT checkpoint56, then evaluates checkpoints16,32,64 on all 300 validation rows. It records the actual replay results and selects its best checkpoint; it does not force the historical score or create a submission. Hardware/software differences can change native generations or the selected checkpoint. No automatic resume or overwrite is supported.

The historical selected model was checkpoint16. The fixed GRPO recipe is fresh AdamW at 1e-6, linear 64-update schedule, seed2102, 16 sources × 8 completions per update, temperature1.2, completion cap128, μ=1, clipping0.2, and β=0.02 against an independently frozen copy of the initial SFT56 policy. The unchanged reward is 1 for official-parser exact correctness, 0.05 for valid-but-wrong format, 0.25 for an unformatted trailing integer matching the provided answer, otherwise0. Group-standardized advantages and the original TRL loss/reduction remain unchanged.

Optional replay of the preceding warm-start stage:

```bash
python /path/to/repo/scripts/reproduce_training.py --stage sft --model /path/to/Qwen2.5-0.5B-Instruct --data-dir /path/to/official-data --output /path/to/new-sft-replay
```

Again, add `--execute` only to train. This runs the original 113-update SFT program from bundled own accepted288, saving and validating28,56,113. The frozen own teacher sees the provided **train** final answer; the student sees only the unchanged question prompt. Full-vocabulary forward KL is evaluated on current-student native prefixes. This is an answer-conditioned own-teacher warm start, followed by mandatory GRPO; it is not a claim to reproduce a complete external paper. Historical SFT-only validation was287/291/291, while the selected post-GRPO model also scored291.

The two replay stages have an explicit checkpoint boundary: GRPO accepts the exact bundled historical SFT56 and its original manifest. It does not silently substitute a newly generated SFT checkpoint whose weights or metadata differ. Replaying the entire ancestry from the pretrained base, or accepting a new SFT lineage, requires a separate declared input contract; it is not claimed by this compact package.

## What changed for portability, and what was tested

The historical R17 entrypoint checked a 622-file prior-experiment activation history with old absolute paths. Its original bytes remain in `training/round17/`. The portable copy changes **only `verify_activation()`** to a new, explicit bundled-input contract: pinned own initializer/manifest, base snapshot, official train SHA, source map, relocated specification, actual CLI arguments, new output, and replay-plan hashes. `provenance/portable_grpo_source.diff` is the complete change. The other19 top-level functions/classes and the entire training `main` AST are identical, including sampler, reward, optimizer, scheduler, reference, loss, and raw evidence collection.

This is a newly prepared replay gate, **not a re-execution of the historical 622-file audit**. The original manifests are never rewritten to make old absolute paths look portable; `provenance/relocation_map.json` explains each boundary. `REPLAY_INPUT_SHA256.json` checks the compact immutable inputs. Hashes provide byte identity, not a digital signature.

The package's new wrapper passed six CPU tests, two real-input dry-runs from a different working directory, and a direct positive execution-gate check without calling training. **The new portable wrapper has not been GPU retrained.** The reported model score and existing submission come from the original completed, audited experiments and fresh inference receipts. See the `provenance/portable_*` records for precise tested scope.

```bash
python -m unittest discover -s /path/to/repo/scripts -p test_replay_contract.py -v
```

## Re-evaluate the supplied final adapter

The following optional command performs real inference on validation only; it requires the model runtime and is separate from the CPU replay preflight:

```bash
python /path/to/repo/project/infer.py --model /path/to/Qwen2.5-0.5B-Instruct --adapter /path/to/repo/adapter --data /path/to/official-data/validation.csv --output /path/to/new-final-validation --evaluate --batch-size 8 --max-new-tokens 128 --repetition-penalty 1.0 --prompt short_eq --seed 42 --threads 8
```

The prompt is global and fixed, with no ID/difficulty routing, retrieval, voting, answer repair, or arithmetic solver. Inference uses one greedy completion, beam1, and the supplied official FINAL parser. Invalid outputs remain the official sentinel rather than being repaired. Use the existing `submission.csv` for the recorded upload.

For a TA who explicitly wants to reproduce test inference, the same unchanged inference program supports this separate optional command. Use a new output filename; this command was documented, not executed during packaging. The training replay commands never create a test submission CSV.

```bash
python /path/to/repo/project/infer.py --model /path/to/Qwen2.5-0.5B-Instruct --adapter /path/to/repo/adapter --data /path/to/official-data/test.csv --sample-submission /path/to/official-data/sample_submission.csv --output /path/to/NEW_submission.csv --batch-size 8 --max-new-tokens 128 --repetition-penalty 1.0 --prompt short_eq --seed 42 --threads 8
```
