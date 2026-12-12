"""Assemble existing verified R18 artifacts only; no model forward or publication.

Default: CPU preflight. --assemble creates new, never-overwritten deliverables.
--self-test exercises only narrow negative gates and native parser/CSV binding.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import zipfile
from importlib.metadata import version
from pathlib import Path, PurePosixPath, PureWindowsPath

sys.dont_write_bytecode = True
ROUND = Path(__file__).resolve().parent
PACKAGER_SHA = '9654bebc2b0e025bea95788f44409ed5973b9109b92a6c56d13d513564145da4'
TEST_SHA = 'f2ecb6f6767e261ddc1e568c4621814af67b9ae1ed87b235e5419ad798da5896'
SAMPLE_SHA = '8ed3e0255c3d571a26ee80f5bae8130816a1700147b72400639697ecf9c478e8'
NAME = 'Zicheng_Zhou_Project2_Round18_GRPO_Upload'
STAGE = 'Project2_Round18_GRPO_Upload'
PUBLIC_URL = 'https://github.com/nyu-zzc/nyu-dl-project2'
PREDICT = ROUND / 'delivery/predict.py'
DELIVERY_DRIVER_SHA = '6f25f3a2d24be2f555d91f1bfb77c972a2739119acbb0ac139708a9a96d12554'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def checked_map(root, values):
    for name, expected in values.items():
        target = (root / name).resolve()
        need(target.is_relative_to(root.resolve()) and sha(target) == expected,
             'Evidence bytes/path differ: ' + name)


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    need(sha(source) == sha(target), 'Copy changed original bytes')


def completed(value, description):
    need(value.get('status') == 'completed' and value.get('passed') is True,
         description + ' is pending, failed or unverified')


def require_inputs(a):
    files = [a.candidate_zip, a.candidate_zip.with_suffix('.package_receipt.json'),
             a.report_dir / 'report.pdf', a.report_dir / 'report_evidence.json',
             a.report_dir / 'report_build.json', a.report_dir / 'visual_review.json',
             a.report_dir / 'executed_evidence.ipynb', a.report_dir / 'source_review.json',
             a.test_output / 'inference_manifest.json', a.test_output / 'predictions.jsonl',
             a.test_output / 'predictions.csv', a.test_output / 'metrics.json', a.test, a.sample,
             PREDICT, PREDICT.with_name('predict_source_review.json'),
             ROUND / 'delivery_equivalence.json', ROUND / 'run_delivery.py',
             ROUND / 'logs/delivery_validation.log', ROUND / 'logs/final_test.log',
             a.validation_output / 'inference_manifest.json', a.validation_output / 'predictions.jsonl',
             a.validation_output / 'predictions.csv', a.validation_output / 'metrics.json']
    need(all(p.is_file() for p in files), 'Pending: complete candidate, report/visual review and native600 evidence are all required')
    need(sha(a.test) == TEST_SHA and sha(a.sample) == SAMPLE_SHA, 'Official test/sample bytes differ')


def extract_candidate(a, temporary, packager):
    receipt = read(a.candidate_zip.with_suffix('.package_receipt.json'))
    completed(receipt, 'Candidate archive receipt')
    need(receipt['zip_sha256'] == sha(a.candidate_zip) and receipt['all_members_verified'] is True,
         'Candidate ZIP differs from its completed receipt')
    with zipfile.ZipFile(a.candidate_zip) as z:
        names = z.namelist()
        need(len(names) == receipt['zip_members'] and len({n.casefold() for n in names}) == len(names), 'Duplicate/missing ZIP members')
        for info in z.infolist():
            p = PurePosixPath(info.filename)
            need(not p.is_absolute() and '..' not in p.parts and '\\' not in info.filename
                 and not PureWindowsPath(info.filename).drive and p.parts[0] == packager.ROOT_NAME,
                 'Unsafe candidate member')
            need((info.external_attr >> 16) & 0o170000 != 0o120000, 'Symlink candidate member rejected')
        z.extractall(temporary)
    model = temporary / packager.ROOT_NAME
    verified = packager.verify_package(model)
    completed(verified, 'Extracted candidate verification')
    return model, receipt, verified


def verify_report(folder, model):
    review = read(folder / 'source_review.json')
    completed(review, 'Report source review')
    checked_map(folder, review['source_sha256'])
    need(sha(folder / 'metadata.json') == review['metadata_sha256'], 'Report metadata changed since review')
    build = read(folder / 'report_build.json')
    need(build['status'] in ['built_awaiting_visual_review', 'completed'] and build['pages'] == 7,
         'Actual seven-page report build is missing')
    checked_map(folder, build['artifact_sha256'])
    visual = read(folder / 'visual_review.json')
    completed(visual, 'Actual visual review')
    need(visual['pdf_sha256'] == sha(folder / 'report.pdf') and visual['pages'] == 7,
         'Visual review does not bind the actual PDF')
    page_reviews = visual['page_reviews']
    need([x['page'] for x in page_reviews] == list(range(1, 8)) and all(x['observed_pass'] is True for x in page_reviews),
         'All seven pages must have been visually inspected')
    for item in page_reviews:
        need(sha(folder / 'rendered_pages' / f"page-{item['page']}.png") == item['image_sha256'], 'Reviewed page changed')
    need(visual['figure_observed_pass'] is True and visual['figure_sha256'] == sha(folder / 'figures/reward_curves.png'), 'Actual figure visual review required')
    import fitz
    with fitz.open(folder / 'report.pdf') as pdf:
        need(len(pdf) == 7 and 'Zicheng Zhou' in pdf[0].get_text() and PUBLIC_URL.replace('https://', '') in pdf[0].get_text(), 'PDF page count/author/public URL mismatch')
    evidence = read(folder / 'report_evidence.json')
    completed(evidence, 'Report evidence')
    selection = read(model / 'provenance/selection.json')['selected']
    final = evidence['final']
    need(final['step'] == selection['step'] == build['selected_checkpoint']
         and final['metrics']['count'] == 300
         and final['metrics']['correct'] == selection['correct'] == build['validation_correct']
         and final['adapter_files_sha256'] == selection['adapter_files_sha256'], 'Report/model selection differs')
    need(evidence['grpo']['completed_steps'] == 300 and [v['step'] for v in evidence['grpo']['validation']] == list(range(50, 301, 50)), 'Incomplete report experiment')
    selected_validation = model / 'provenance/validations' / str(selection['step'])
    for name, expected in final['evidence_sha256'].items():
        need(sha(selected_validation / name) == expected, 'Report native validation differs from candidate')
    need(final['metrics'] == read(selected_validation / 'metrics.json'), 'Report difficulty/invalid metrics differ from candidate')
    notebook = read(folder / 'executed_evidence.ipynb')
    cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    need(bool(cells) and all(type(c.get('execution_count')) is int and c['execution_count'] > 0 for c in cells), 'Notebook must actually be executed')
    need(not any(o.get('output_type') == 'error' for c in cells for o in c.get('outputs', [])), 'Notebook contains execution errors')
    need(build['notebook']['all_executed'] is True and build['notebook']['executed_code_cells'] == len(cells), 'Notebook execution receipt differs')
    metadata = read(folder / 'metadata.json')
    need(metadata['kaggle']['status'] in ['pending', 'user_reported'], 'Unsupported online score claim')
    return evidence, selection, {'pdf_sha256': sha(folder / 'report.pdf'), 'pages': 7,
        'visual_review_sha256': sha(folder / 'visual_review.json'), 'report_build_sha256': sha(folder / 'report_build.json'),
        'evidence_sha256': sha(folder / 'report_evidence.json'), 'executed_notebook_sha256': sha(folder / 'executed_evidence.ipynb'),
        'executed_code_cells': len(cells), 'kaggle': metadata['kaggle']}


def compare_native_csv(native, submission, test, sample, parser, tokenizer, eos):
    need(len(native) == len(submission) == len(test) == len(sample) == 600, 'Exactly600 test rows required')
    expected_ids = [x['id'] for x in test]
    need(len(set(expected_ids)) == 600 and expected_ids == [x['id'] for x in sample] == [x['id'] for x in submission] == [x['id'] for x in native], 'Test/sample/native/CSV ID or order mismatch')
    need(all(set(x) == {'id', 'answer'} for x in submission), 'Submission must have exactly id,answer columns')
    texts = tokenizer.batch_decode([x['completion_ids'] for x in native], skip_special_tokens=True)
    invalid = 0
    for raw, out, question, text in zip(native, submission, test, texts):
        ids = raw['completion_ids']
        need(1 <= len(ids) <= 128 and all(type(x) is int and 0 <= x < 151936 for x in ids), 'Invalid native token IDs')
        need(raw['expression'] == question['expression'] and raw['generated_text'] == text
             and raw['completion_tokens_including_eos'] == len(ids), 'Native source/text/length mismatch')
        stops = [i for i, x in enumerate(ids) if x in eos]
        terminated = bool(stops)
        need((not stops and len(ids) == 128) or stops == [len(ids) - 1], 'First nativeEOS/token-cap contract mismatch')
        need(raw['terminated_with_eos'] is terminated, 'EOS flag differs')
        value = parser.parse_answer(text)
        need(raw['parsed_answer'] == value and raw['valid_format'] == (value != parser.INVALID)
             and out['answer'] == str(value), 'CSV is not the unchanged official parser output')
        need('reference_answer' not in raw and 'correct' not in raw, 'Test predictions must not contain provided truth/correctness fields')
        invalid += value == parser.INVALID
    return invalid


def verify_prediction_source(model):
    review = read(PREDICT.with_name('predict_source_review.json'))
    completed(review, 'General CSV prediction source review')
    need(review['driver_sha256'] == sha(PREDICT), 'Reviewed prediction entry changed')
    module = load('delivered_generic_prediction_contract', PREDICT)
    need(review['helper_sha256'] == module.HELPER_SHA256, 'Prediction helper review differs')
    checked_map(model / 'project', module.HELPER_SHA256)
    return {'predict.py': sha(PREDICT), **{'model/project/' + n: h for n, h in module.HELPER_SHA256.items()}}


def verify_prediction_manifest(folder, model, selection, expected_sources, count, data_sha):
    m = read(folder / 'inference_manifest.json')
    need(m['status'] == 'completed' and m['count'] == count and m['data_sha256'] == data_sha, 'Incomplete generic prediction pass')
    need(m['entrypoint'] == 'predict.py' and m['entrypoint_sha256'] == sha(PREDICT)
         and m['source_sha256'] == expected_sources, 'Generic prediction source identity differs')
    need(m['helper_sha256'] == {n.removeprefix('model/project/'): v for n, v in expected_sources.items() if n.startswith('model/project/')},
         'Generic prediction helper identity differs')
    need(m['do_sample'] is False and m['max_new_tokens'] == 128 and m['num_beams'] == 1
         and m['num_return_sequences'] == 1 and m['batch_size'] == 8 and m['seed'] == 42
         and m['answer_repairs'] == 0 and m['resampling'] is False and m['repetition_penalty'] == 1.1
         and m['base_dtype'] == 'bfloat16' and m['attention_implementation'] == 'sdpa'
         and m['conditions_on_id_or_difficulty'] is False and m['answer_used_in_prompt'] is False
         and m['prompt_truncation'] is False, 'Generic fixed inference protocol differs')
    need(m['adapter_files_sha256'] == selection['adapter_files_sha256'], 'Prediction adapter is not selected GRPO')
    original = model / 'provenance/prompt_original.json'
    need(m['prompt_sha256'] == sha(original) and m['prompt'] == read(original), 'Prediction fixed prompt differs')
    need(m['checkpoint_metadata_sha256'] == sha(model / 'provenance/checkpoint_metadata_original.json'), 'Prediction checkpoint metadata differs')
    need(m['generation_config_sha256'] == read(model / 'project/base_snapshot_manifest.json')['files']['generation_config.json']['sha256'], 'Generation configuration differs from frozen snapshot')
    need(set(m['evidence_sha256']) == {'predictions.jsonl', 'predictions.csv', 'metrics.json'}, 'Incomplete native inference evidence map')
    checked_map(folder, m['evidence_sha256'])
    need(m['native_eos_token_ids'] == [151645, 151643], 'Pinned native EOS configuration differs')
    return m


def verify_entry_equivalence(a, model, selection, expected_sources):
    candidate = model / 'provenance/validations' / str(selection['step'])
    original = read(candidate / 'inference_manifest.json')
    verify_prediction_manifest(a.validation_output, model, selection, expected_sources, 300, original['data_sha256'])
    first = [json.loads(x) for x in (candidate / 'predictions.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    second = [json.loads(x) for x in (a.validation_output / 'predictions.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    fields = ['id', 'expression', 'difficulty', 'generated_text', 'parsed_answer', 'valid_format',
              'completion_ids', 'completion_tokens_including_eos', 'terminated_with_eos']
    need(len(first) == len(second) == 300 and all(all(x[k] == y[k] for k in fields) for x, y in zip(first, second)),
         'New entry has not reproduced all300 native outputs/token IDs')
    need(read(a.validation_output / 'metrics.json') == read(candidate / 'metrics.json'), 'Generic entry validation metrics differ')
    # Bind the root's real validation-before-test orchestration, without rewriting its receipt.
    receipt_path = ROUND / 'delivery_equivalence.json'
    receipt = read(receipt_path)
    completed(receipt, 'Actual delivery equivalence receipt')
    need(sha(ROUND / 'run_delivery.py') == DELIVERY_DRIVER_SHA, 'Reviewed validation-before-test driver changed')
    need(receipt['selected_step'] == selection['step'] and receipt['count'] == 300
         and receipt['entrypoint_sha256'] == sha(PREDICT)
         and receipt['selection_sha256'] == sha(model / 'provenance/selection.json')
         and receipt['original_validation_manifest_sha256'] == sha(candidate / 'inference_manifest.json')
         and receipt['delivery_validation_manifest_sha256'] == sha(a.validation_output / 'inference_manifest.json')
         and receipt['exact_native_text_token_ids_and_predictions_match'] is True
         and receipt['csv_bytes_match'] is True and receipt['metrics_match'] is True,
         'Root equivalence receipt does not bind these actual artifacts')
    need(set(receipt['comparison_files']) == {'predictions.jsonl', 'predictions.csv', 'metrics.json'}, 'Incomplete equivalence comparison map')
    checked_map(a.validation_output, receipt['comparison_files'])
    need(sha(candidate / 'predictions.jsonl') == sha(a.validation_output / 'predictions.jsonl'), 'Original/fresh native bytes differ')
    need(sha(a.validation_output / 'predictions.csv') == original['evidence_sha256']['predictions.csv'], 'Original/fresh validation CSV bytes differ')
    command = receipt['validation_command']
    need(command.count('--output') == command.count('--adapter') == command.count('--data') == 1
         and Path(command[command.index('--output') + 1]).resolve() == a.validation_output.resolve()
         and Path(command[command.index('--adapter') + 1]).resolve() == Path(selection['adapter']).resolve(),
         'Recorded delivery invocation paths differ')
    return {'status': 'completed', 'passed': True, 'rows': 300, 'fields': fields, 'all_equal': True,
        'old_predictions_sha256': sha(candidate / 'predictions.jsonl'),
        'new_predictions_sha256': sha(a.validation_output / 'predictions.jsonl'),
        'new_manifest_sha256': sha(a.validation_output / 'inference_manifest.json'),
        'root_equivalence_receipt_sha256': sha(receipt_path), 'root_delivery_driver_sha256': DELIVERY_DRIVER_SHA,
        'invocation_logs_sha256': {n: sha(ROUND / 'logs' / n) for n in ['delivery_validation.log', 'final_test.log']}}


def verify_test(a, model, selection, packager, expected_sources):
    m = verify_prediction_manifest(a.test_output, model, selection, expected_sources, 600, TEST_SHA)
    common = packager.load_project(model / 'project')
    tokenizer = common.load_tokenizer(a.model)  # Pinned CPU tokenizer only; never loads model weights.
    parser = load('upload_official_parser', model / 'project/official/reward.py')
    native = [json.loads(line) for line in (a.test_output / 'predictions.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    invalid = compare_native_csv(native, rows(a.test_output / 'predictions.csv'), rows(a.test), rows(a.sample), parser, tokenizer, m['native_eos_token_ids'])
    metrics = read(a.test_output / 'metrics.json')
    need(metrics == {'count': 600, 'valid_format': 600 - invalid, 'invalid': invalid}, 'Test metric does not match native parser counts')
    return {'count': 600, 'invalid': invalid, 'IDs_and_order_match': True,
        'native_tokens_decode_to_text': True, 'CSV_exact_official_parser': True,
        'single_pass_recorded': True, 'completed_inference_manifest_sha256': sha(a.test_output / 'inference_manifest.json'),
        'native_predictions_sha256': sha(a.test_output / 'predictions.jsonl'), 'submission_sha256': sha(a.test_output / 'predictions.csv'),
        'test_sha256': TEST_SHA, 'sample_submission_sha256': SAMPLE_SHA,
        'measurement_scope': 'Verifies this complete600 record set and frozen one-pass inference contract; does not infer process-launch count from absent global invocation logs.'}


def requirements(evidence):
    software = evidence['grpo']['software']
    need(software['torch'] == '2.8.0+cu128', 'Unexpected recorded PyTorch CUDA build')
    packages = ['transformers', 'trl', 'peft', 'accelerate', 'datasets', 'safetensors', 'huggingface_hub',
                'tokenizers', 'numpy', 'reportlab', 'matplotlib', 'PyMuPDF', 'nbformat', 'nbclient', 'ipykernel', 'IPython', 'jupyter_client']
    installed = {name: version(name) for name in packages}
    for name, value in software.items():
        need(version(name) == value, 'Installed dependency differs from actual run: ' + name)
    return '# Install torch2.8.0+cu128 first using README command. Python3.12 was used.\n' + ''.join(f'{k}=={v}\n' for k, v in installed.items()), installed


def readme(selection, evidence, test_receipt):
    n = selection['correct']
    return f'''# Zicheng Zhou — Project2 final course upload

Public repository: {PUBLIC_URL}

## Files to submit

- Kaggle: upload **submission.csv** (600 rows; exactly id,answer). The separately exported neutral `_submission.csv` is byte-identical.
- Brightspace/course report: **report.pdf**,7pages including references. Use the current public repository URL above where requested.
- **executed_evidence.ipynb**: actually executed CPU summaries of saved training artifacts. It does not rerun GPU training.
- **model/**: selected GRPO checkpoint and exact inference/replay sources. Its child README correctly describes the original model-only archive as containing no submission CSV; this parent course package adds the verified CSV/report.
- **predict.py**: delivered general CSV inference entry; it uses the unchanged model/project helpers, supports teacher hidden questions, and was checked against all300 original native validation outputs before the600 pass.
- **report_source/**: evidence JSON, figures/source CSVs, builders, notebook, page renders and visual review.
- **final_test/**: original600 native output records, original CSV, metrics and inference manifest.

Selected checkpoint: GRPO{selection['step']} of the completed300-update run. Development validation: **{n}/300 ({n/3:.2f}%)**, with995,328 saved LoRA parameters. This is not a Kaggle score. No new online score is inferred; any separately user-reported score belongs to its explicitly identified submission.

The CSV was copied unchanged from the original one-pass greedy inference output. All600 IDs/order match the official test and sample template; each answer equals the original official parser applied to that row's native generated text. Invalid outputs: {test_receipt['invalid']}. No answer computation, repair, ensemble or additional generation was performed by packaging.

## Environment and pinned base

Python3.12; actual GPU training used {evidence['grpo']['gpu']}. Install PyTorch CUDA12.8 explicitly, then the other pinned libraries:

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
python predict.py --model /path/to/local_base --prompt model/prompt_local.json --adapter model/checkpoints/checkpoint-{selection['step']} --data /path/to/questions.csv --output /path/to/new-predictions
```

The delivered entry accepts any nonempty CSV with unique nonempty `id` and `expression` fields. Optional `answer` is used only for validation metrics; IDs and difficulty never enter the prompt. It preserves seed42/batch8/BF16/SDPA, greedy128, dual EOS, repetition penalty1.1 and the original official parser. No hidden-data hash allowlist applies to this new entry. The historical model/project/infer_fixed.py is retained unchanged for provenance; use root predict.py for fresh teacher questions.

To inspect the training replay plan, run `python run_pipeline.py --model /path/to/local_base --train /path/to/train.csv --validation /path/to/validation.csv --prompt prompt_local.json --runs /path/to/new-runs --micro-batch 8` from model/. Add `--execute` only when intentionally launching real GPU training. The relocated replay has not been GPU rerun during packaging. All three SFT rounds start fresh and use cumulative own-generated train-only trajectories; GRPO follows SFT3. Only completed GRPO checkpoints were eligible.

For the evidence notebook, open the root notebook from this directory; its fallback reads report_source/report_evidence.json and the matching saved figures. The builders operate on saved completed evidence and do not call a model. Original training raw/optimizer files omitted by the compact model archive remain in the experiment workspace; their original hashes and this limitation are retained in the child provenance.

The supplied submission is already generated; this assembler does not trigger another test run. Source-method attribution and Code/LLM assistance are disclosed in the report. Full intermediate process correctness is not implied by final-answer matching.
'''


def verify_directory(folder):
    inventory = read(folder / 'FILE_SHA256.json')['files_sha256']
    files = {p.relative_to(folder).as_posix(): p for p in folder.rglob('*') if p.is_file() and p.name != 'FILE_SHA256.json'}
    # Child model manifest is an ordinary parent-manifest member, not excluded.
    files.update({p.relative_to(folder).as_posix(): p for p in folder.rglob('FILE_SHA256.json') if p != folder / 'FILE_SHA256.json'})
    need(set(files) == set(inventory), 'Upload member set differs')
    checked_map(folder, inventory)
    return inventory


def run(a):
    require_inputs(a)
    packager_path = ROUND / 'package_candidate.py'
    need(sha(packager_path) == PACKAGER_SHA, 'Reviewed candidate verifier changed')
    packager = load('upload_candidate_verifier', packager_path)
    with tempfile.TemporaryDirectory(prefix='upload_preflight_', dir=ROUND) as temporary:
        model, candidate, verified = extract_candidate(a, Path(temporary), packager)
        evidence, selection, report_receipt = verify_report(a.report_dir, model)
        expected_sources = verify_prediction_source(model)
        equivalence = verify_entry_equivalence(a, model, selection, expected_sources)
        test_receipt = verify_test(a, model, selection, packager, expected_sources)
        req, installed = requirements(evidence)
        receipt = {'status': 'completed', 'passed': True, 'mode': 'assemble' if a.assemble else 'preflight',
            'assembler_sha256': sha(__file__), 'candidate_archive_sha256': candidate['zip_sha256'],
            'candidate_original_members': candidate['zip_members'], 'candidate_verified': verified,
            'selected_step': selection['step'], 'development_validation_correct': selection['correct'],
            'report': report_receipt, 'test': test_receipt, 'prediction_entry_300_equivalence': equivalence,
            'prediction_source_review_sha256': sha(PREDICT.with_name('predict_source_review.json')),
            'requirements_versions': installed,
            'GPU_used': False, 'model_forward': False, 'new_predictions_generated': False, 'published': False}
        if not a.assemble:
            return receipt
        stage = a.output_dir / STAGE
        archive = a.output_dir / (NAME + '.zip')
        standalone = a.output_dir / 'Zicheng_Zhou_Project2_Round18_GRPO_submission.csv'
        audit = a.output_dir / (NAME + '.assembly_receipt.json')
        need(not any(p.exists() for p in [stage, archive, standalone, audit]), 'New output paths required; existing assets are never overwritten')
        a.output_dir.mkdir(parents=True, exist_ok=True)
        stage.mkdir()
        shutil.copytree(model, stage / 'model')
        # Every candidate member including its own manifest is kept byte-identical.
        for p in model.rglob('*'):
            if p.is_file():
                need(sha(p) == sha(stage / 'model' / p.relative_to(model)), 'Original candidate member changed')
        packager.verify_package(stage / 'model')
        for p in a.report_dir.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                copy(p, stage / 'report_source' / p.relative_to(a.report_dir))
        copy(a.report_dir / 'report.pdf', stage / 'report.pdf')
        copy(a.report_dir / 'executed_evidence.ipynb', stage / 'executed_evidence.ipynb')
        for n in ['inference_manifest.json', 'predictions.jsonl', 'predictions.csv', 'metrics.json']:
            copy(a.test_output / n, stage / 'final_test' / n)
            copy(a.validation_output / n, stage / 'entry_validation' / n)
        copy(PREDICT, stage / 'predict.py')
        copy(PREDICT.with_name('predict_source_review.json'), stage / 'provenance/predict_source_review.json')
        copy(ROUND / 'delivery_equivalence.json', stage / 'provenance/delivery_equivalence.json')
        copy(ROUND / 'run_delivery.py', stage / 'provenance/run_delivery.py')
        for n in ['delivery_validation.log', 'final_test.log']:
            copy(ROUND / 'logs' / n, stage / 'provenance/delivery_logs' / n)
        copy(a.test_output / 'predictions.csv', stage / 'submission.csv')
        copy(a.test_output / 'predictions.csv', standalone)
        copy(Path(__file__), stage / 'provenance/assemble_upload.py')
        copy(a.candidate_zip.with_suffix('.package_receipt.json'), stage / 'provenance/candidate_package_receipt.json')
        (stage / '.gitattributes').write_bytes(b'* -text\n')
        (stage / 'requirements.txt').write_text(req, encoding='utf-8')
        (stage / 'README.md').write_text(readme(selection, evidence, test_receipt), encoding='utf-8')
        write(stage / 'ASSEMBLY_EVIDENCE.json', receipt)
        inventory = {p.relative_to(stage).as_posix(): sha(p) for p in stage.rglob('*') if p.is_file()}
        write(stage / 'FILE_SHA256.json', {'schema': 1, 'files_sha256': inventory, 'note': 'Byte inventory, not a cryptographic signature.'})
        verify_directory(stage)
        expected = {STAGE + '/' + n: value for n, value in inventory.items()}
        expected[STAGE + '/FILE_SHA256.json'] = sha(stage / 'FILE_SHA256.json')
        with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for name in sorted(expected):
                z.write(stage / name.removeprefix(STAGE + '/'), name)
        with zipfile.ZipFile(archive) as z:
            need(len(z.namelist()) == len(expected) and set(z.namelist()) == set(expected), 'Final ZIP member set differs')
            for name, value in expected.items():
                need(hashlib.sha256(z.read(name)).hexdigest() == value, 'Final ZIP member hash differs')
        receipt.update(zip_sha256=sha(archive), zip_members=len(expected), zip_bytes=archive.stat().st_size,
            all_members_verified=True, original_candidate_members_preserved=True,
            staging_directory=str(stage.resolve()), archive=str(archive.resolve()),
            standalone_submission=str(standalone.resolve()), standalone_submission_sha256=sha(standalone))
        write(audit, receipt)
        return receipt


def self_test():
    import unittest
    class Gates(unittest.TestCase):
        def test_missing_artifacts_refused_before_any_build(self):
            a = argparse.Namespace(candidate_zip=ROUND / 'absent.zip', report_dir=ROUND / 'absent_report',
                test_output=ROUND / 'absent_test', validation_output=ROUND / 'absent_validation',
                test=ROUND / 'absent.csv', sample=ROUND / 'absent_sample.csv')
            with self.assertRaisesRegex(ValueError, 'Pending'):
                require_inputs(a)
        def test_uncompleted_receipt_refused(self):
            for value in [{'status': 'running', 'passed': True}, {'status': 'completed', 'passed': None}]:
                with self.assertRaises(ValueError):
                    completed(value, 'fixture')
        def test_csv_cannot_override_native_parser_or_order(self):
            class Parser:
                INVALID = -999999
                @staticmethod
                def parse_answer(text):
                    return int(text.removeprefix('FINAL: '))
            class Tokenizer:
                @staticmethod
                def batch_decode(ids, **kw):
                    return ['FINAL: 7' for _ in ids]
            native = [{'id':str(i), 'expression':'uninterpreted', 'generated_text':'FINAL: 7',
                'parsed_answer':7, 'valid_format':True, 'completion_ids':[22,151645],
                'completion_tokens_including_eos':2,'terminated_with_eos':True} for i in range(600)]
            submission = [{'id':str(i),'answer':'7'} for i in range(600)]
            test = [{'id':str(i),'expression':'uninterpreted'} for i in range(600)]
            sample = [{'id':str(i)} for i in range(600)]
            self.assertEqual(compare_native_csv(native,submission,test,sample,Parser,Tokenizer,[151645,151643]),0)
            submission[1]['answer']='8'
            with self.assertRaises(ValueError):
                compare_native_csv(native,submission,test,sample,Parser,Tokenizer,[151645,151643])
            submission[1]['answer']='7';submission[0],submission[1]=submission[1],submission[0]
            with self.assertRaises(ValueError):
                compare_native_csv(native,submission,test,sample,Parser,Tokenizer,[151645,151643])
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Gates))
    need(result.wasSuccessful(), 'Assembler negative contract tests failed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate-zip', type=Path)
    p.add_argument('--report-dir', type=Path, default=ROUND / 'report')
    p.add_argument('--test-output', type=Path, default=ROUND / 'final_test')
    p.add_argument('--validation-output', type=Path, default=ROUND / 'delivery_validation')
    p.add_argument('--test', type=Path)
    p.add_argument('--sample', type=Path)
    p.add_argument('--model', type=Path, help='Pinned base directory, used only for CPU tokenizer verification')
    p.add_argument('--output-dir', type=Path, default=ROUND.parents[1] / 'outputs')
    p.add_argument('--assemble', action='store_true')
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if a.self_test:
        need(not a.assemble, 'Self-test cannot assemble')
        self_test()
        return
    need(all(getattr(a,n) is not None for n in ['candidate_zip','test','sample','model']), 'Supply candidate ZIP, official test/sample and pinned tokenizer model directory')
    print(json.dumps(run(a), indent=2))


if __name__ == '__main__':
    main()
