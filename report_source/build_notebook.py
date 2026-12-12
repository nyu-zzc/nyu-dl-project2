"""Create and really execute a CPU-only saved-evidence notebook with nbclient.

No cell loads a language model, runs a GPU, generates predictions, or claims to
have executed historical training. The image display is from the actual plot.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
import nbformat
from nbclient import NotebookClient


def execute_cpu_notebook(notebook, directory):
    """Real kernel, current interpreter; all runtime files stay in the workspace."""
    with tempfile.TemporaryDirectory(prefix='notebook_cpu_', dir=directory) as tmp:
        root = Path(tmp)
        overrides = {name: str(root / leaf) for name, leaf in {
            'IPYTHONDIR': 'ipython', 'JUPYTER_RUNTIME_DIR': 'runtime',
            'JUPYTER_CONFIG_DIR': 'config', 'JUPYTER_DATA_DIR': 'data'}.items()}
        old = {key: os.environ.get(key) for key in overrides}
        for value in overrides.values():
            Path(value).mkdir(parents=True, exist_ok=True)
        kernel = root / 'data/kernels/python3'
        kernel.mkdir(parents=True)
        (kernel / 'kernel.json').write_text(json.dumps({
            'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
            'display_name': 'Python 3 (CPU evidence)', 'language': 'python', 'env': overrides}), encoding='utf-8')
        try:
            os.environ.update(overrides)
            client = NotebookClient(notebook, timeout=120, kernel_name='python3',
                                    resources={'metadata': {'path': str(directory.resolve())}})
            client.execute()
        finally:
            for key, value in old.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
    return notebook


def build(evidence_path, output):
    evidence = json.loads(evidence_path.read_text(encoding='utf-8'))
    if evidence.get('status') != 'completed' or evidence.get('passed') is not True:
        raise ValueError('Completed evidence required before executing the notebook')
    if not (evidence_path.parent / 'figures/reward_curves.png').exists():
        raise ValueError('Actual completed reward figure required')
    if output.parent.resolve() != evidence_path.parent.resolve():
        raise ValueError('Place notebook beside report_evidence.json for portable execution')
    nbf = nbformat.v4
    notebook = nbf.new_notebook(cells=[
        nbf.new_markdown_cell('# Round18 executed evidence notebook\n\n**Zicheng Zhou**\n\n'
                             'This notebook actually executes CPU reads and summaries of saved experiment evidence. '
                             'The GPU training and validation happened in the separately recorded pipeline; these cells do not replay or simulate them. '
                             'No model, test predictions or test labels are loaded.\n\n'
                             'Public code: https://github.com/nyu-zzc/nyu-dl-project2'),
        nbf.new_code_cell("from pathlib import Path\nimport json, hashlib\np = Path('report_evidence.json')\n"
                          "if not p.exists():\n    p = Path('report_source/report_evidence.json')\n"
                          "e = json.loads(p.read_text(encoding='utf-8'))\n"
                          "assert e['status'] == 'completed' and e['passed'] is True\n"
                          "assert e['grpo']['completed_steps'] == 300\n"
                          "print('Evidence SHA256:', hashlib.sha256(p.read_bytes()).hexdigest())\n"
                          "print('Executed now: CPU artifact reads only; no GPU training or inference.')"),
        nbf.new_markdown_cell('## Final saved adapter and exact validation metrics\n\n'
                             'These counts are derived from all 300 saved native outputs and the supplied validation labels. '
                             'They are development-set measurements; the new Kaggle score is pending unless explicitly reported separately.'),
        nbf.new_code_cell("f = e['final']\nm = f['metrics']\n"
                          "print('Selected completed GRPO checkpoint:', f['step'])\n"
                          "print('Saved learned parameters:', f['saved_lora_parameters'])\n"
                          "print('Saved LoRA tensors:', f['saved_lora_tensors'])\n"
                          "print(f\"Validation: {m['correct']}/{m['count']} ({100*m['accuracy']:.4f}%)\")\n"
                          "print('Difficulty:', json.dumps(m['per_difficulty'], sort_keys=True))\n"
                          "print('Invalid outputs:', m['invalid'])\n"
                          "print('Adapter hashes:', json.dumps(f['adapter_files_sha256'], sort_keys=True))"),
        nbf.new_markdown_cell('## Baselines, SFT-only and all scheduled GRPO results\n\n'
                             'Starter baselines use a different prompt and 64-token limit. New stages share the fixed six-example prompt and 128-token limit. '
                             'Distillation rounds vary teachers, accepted corpora and compute; this is not a matched-compute causal comparison.'),
        nbf.new_code_cell("for b in e['baselines']:\n"
                          "    m = b['metrics_recomputed_from_saved_native_text']\n"
                          "    print(b['name'], m['correct'], '/ 300; starter protocol')\n"
                          "print('Same-prompt frozen base:', e['base']['metrics']['correct'], '/ 300')\n"
                          "for s in e['sft']:\n"
                          "    print('SFT', s['round'], s['validation']['metrics']['correct'], '/ 300;', s['completed_steps'], 'updates')\n"
                          "for v in e['grpo']['validation']:\n"
                          "    print('GRPO', v['step'], v['metrics']['correct'], '/ 300; invalid', v['metrics']['invalid'])"),
        nbf.new_markdown_cell('## Actual reward history\n\n'
                             'All 300 rollout means are retained. Gray shows each update, teal shows non-overlapping five-update means. '
                             'Validation is a separate exact-match measure. One seed, no confidence intervals.\n\n'
                             'Portable figure: `figures/reward_curves.png` (inside `report_source/` in the final package).'),
        nbf.new_code_cell("from IPython.display import display, Image\n"
                          "r = e['grpo']['rewards']\nassert [x['step'] for x in r] == list(range(1, 301))\n"
                          "print('Recorded rollout updates:', len(r))\n"
                          "print('Native GRPO completions:', sum(x['sampled_completions'] for x in r))\n"
                          "print('Native GRPO completion tokens:', sum(x['generated_tokens'] for x in r))\n"
                          "print('Mean of all per-update shaped rewards:', sum(x['mean_reward'] for x in r)/len(r))\n"
                          "display(Image(filename=str(p.parent / 'figures/reward_curves.png'), width=900))"),
        nbf.new_markdown_cell('## Compute accounting and provenance limits\n\n'
                             'Times refer to successfully completed R18 stages, including their instrumentation. '
                             'Earlier demonstration ancestry, metadata setup failure and the wider historical search are outside this total. '
                             'The entire 300-update GRPO run was completed even when an earlier checkpoint was selected.'),
        nbf.new_code_cell("print('GPU used by historical training:', e['grpo']['gpu'])\n"
                          "print('Executed-stage totals:', json.dumps(e['totals'], indent=2))\n"
                          "print('Preserved setup failure:', json.dumps(e['preserved_setup_failure'], indent=2))\n"
                          "print('New model inference in this notebook:', e['new_inference_executed'])\n"
                          "print('Limits:', '\\n'.join(e['limitations']))"),
        nbf.new_markdown_cell('## Attribution\n\n'
                             'Recipe adapted from [adhyayanverma/grpo-arithmetic-lora, commit d759a3d99a7a93ccb38744dfc92651515af0e5f1]'
                             '(https://github.com/adhyayanverma/grpo-arithmetic-lora/tree/d759a3d99a7a93ccb38744dfc92651515af0e5f1). '
                             'Our own official-train trajectories and new training were used; no external adapter or predictions were imported. '
                             'Implementation, debugging and report preparation were assisted by OpenAI Codex. '
                             'This notebook does not claim that the external author\'s experimental results were reproduced.')
    ], metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                 'language_info': {'name': 'python'},
                 'evidence_execution': {'kind': 'CPU reads of saved actual artifacts',
                                        'gpu_training_executed_by_notebook': False,
                                        'model_inference_executed_by_notebook': False}})
    execute_cpu_notebook(notebook, evidence_path.parent)
    nbformat.validate(notebook)
    nbformat.write(notebook, output)
    return {'executed_code_cells': sum(c.cell_type == 'code' for c in notebook.cells),
            'all_executed': all(c.execution_count is not None for c in notebook.cells if c.cell_type == 'code'),
            'gpu_used': False, 'new_inference': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(build(a.evidence.resolve(), a.output.resolve())))


if __name__ == '__main__':
    main()
