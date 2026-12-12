"""CPU-only final report orchestration. --build waits for no stages: it refuses incomplete evidence."""
import argparse
import json
import sys
from pathlib import Path
from collect_evidence import collect, readiness, read, write, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--round-root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--build', action='store_true')
    a = p.parse_args()
    folder = Path(__file__).resolve().parent
    if not a.build:
        print(json.dumps(readiness(a.round_root)))
        return
    if a.data_dir is None:
        raise ValueError('--data-dir is required for label/hash verification')
    # Complete verification happens before any final PDF/notebook is written.
    evidence = collect(a.round_root.resolve(), a.data_dir.resolve())
    write(folder / 'report_evidence.json', evidence)
    from plot_report import plot
    from build_report import build
    from build_notebook import build as notebook_build
    plot(evidence, folder / 'figures')
    build(evidence, read(folder / 'metadata.json'), folder / 'figures', folder / 'report.pdf')
    notebook = notebook_build(folder / 'report_evidence.json', folder / 'executed_evidence.ipynb')
    import fitz
    rendered = folder / 'rendered_pages'
    rendered.mkdir(exist_ok=True)
    with fitz.open(folder / 'report.pdf') as document:
        if len(document) != 7:
            raise ValueError('Expected seven pages, below the eight-page limit')
        texts = [page.get_text() for page in document]
        if 'Zicheng Zhou' not in texts[0] or 'github.com/nyu-zzc/nyu-dl-project2' not in texts[0]:
            raise ValueError('Missing first-page attribution/public link')
        for index, page in enumerate(document, 1):
            page.get_pixmap(matrix=fitz.Matrix(1.6, 1.6), alpha=False).save(rendered / f'page-{index}.png')
    artifacts = {p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob('*') if p.is_file()
                 and '__pycache__' not in p.parts and p.name not in ('report_build.json', 'visual_review.json')}
    receipt = {'status': 'built_awaiting_visual_review', 'passed': None, 'pages': 7,
               'selected_checkpoint': evidence['final']['step'], 'validation_correct': evidence['final']['metrics']['correct'],
               'native_validation_count': 300, 'notebook': notebook,
               'artifact_sha256': artifacts, 'gpu_used': False, 'new_inference': False,
               'visual_review': 'Every rendered page and the figure must be inspected before delivery.'}
    write(folder / 'report_build.json', receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != 'artifact_sha256'}))


if __name__ == '__main__':
    main()
