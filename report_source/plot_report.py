"""Plot actual completed evidence only. Python/matplotlib; no model execution."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(evidence, output):
    if evidence['status'] != 'completed' or len(evidence['grpo']['rewards']) != 300:
        raise ValueError('All 300 completed reward records required')
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 8,
                         'axes.labelsize': 8, 'axes.titlesize': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white',
                         'savefig.facecolor': 'white'})
    fig = plt.figure(figsize=(7.2, 5.5), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    a, b, c = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    rewards = evidence['grpo']['rewards']
    x = [r['step'] for r in rewards]
    y = [r['mean_reward'] for r in rewards]
    a.plot(x, y, color='#B7C4CE', linewidth=.65, label='Every update')
    bins = [rewards[i:i + 5] for i in range(0, 300, 5)]
    a.plot([sum(r['step'] for r in z) / len(z) for z in bins],
           [sum(r['mean_reward'] for r in z) / len(z) for z in bins],
           color='#177E89', linewidth=1.2, label='5-update mean')
    a.set(xlabel='GRPO optimizer update', ylabel='Mean shaped reward', ylim=(0, 1.02), xlim=(0, 301))
    a.legend(frameon=False, fontsize=7, loc='lower right')
    vals = evidence['grpo']['validation']
    b.plot([v['step'] for v in vals], [v['metrics']['correct'] for v in vals],
           color='#365F91', marker='o', markersize=3, linewidth=1.2, label='GRPO')
    reference = evidence['sft'][-1]['validation']['metrics']['correct']
    b.axhline(reference, linestyle='--', linewidth=.8, color='#777777', label='SFT3')
    lo = min(reference, *(v['metrics']['correct'] for v in vals))
    b.set(xlabel='GRPO optimizer update', ylabel='Exact matches / 300', xlim=(40, 310),
          ylim=(max(0, lo - 3), 301), xticks=[50, 100, 150, 200, 250, 300])
    b.legend(frameon=False, fontsize=7, loc='lower right')
    names = ['Base', 'SFT1', 'SFT2', 'SFT3', 'Selected GRPO']
    values = [evidence['base']['metrics']['correct'],
              *(v['validation']['metrics']['correct'] for v in evidence['sft']),
              evidence['final']['metrics']['correct']]
    c.scatter(range(5), values, s=27, color=['#74808C', '#177E89', '#177E89', '#177E89', '#365F91'], zorder=3)
    for i, value in enumerate(values):
        c.annotate(str(value), (i, value), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=8)
    c.set(xticks=list(range(5)), xticklabels=names, ylabel='Exact matches / 300',
          ylim=(max(0, min(values) - 8), 306), xlim=(-.35, 4.35))
    c.text(.5, -.23, 'Same prompt; stages differ in teacher, corpus and compute (one seed).',
           transform=c.transAxes, ha='center', fontsize=7, color='#526372')
    for ax, label in zip((a, b, c), ('a', 'b', 'c')):
        ax.set_title(label, loc='left', fontweight='bold')
        ax.grid(axis='y', color='#E5EAEE', linewidth=.45)
        ax.set_axisbelow(True)
    fig.savefig(output / 'reward_curves.png', dpi=600, bbox_inches='tight')
    fig.savefig(output / 'reward_curves.pdf', dpi=600, bbox_inches='tight')
    fig.savefig(output / 'reward_curves.svg', dpi=600, bbox_inches='tight')
    plt.close(fig)
    with (output / 'reward_source_data.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rewards[0]))
        writer.writeheader()
        writer.writerows(rewards)
    with (output / 'validation_source_data.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['stage', 'step', 'correct', 'count', 'easy', 'medium', 'hard', 'invalid'])
        stages = [('base', 0, evidence['base']['metrics'])]
        stages += [(f'SFT{v["round"]}', v['completed_steps'], v['validation']['metrics']) for v in evidence['sft']]
        stages += [('GRPO', v['step'], v['metrics']) for v in vals]
        for name, step, m in stages:
            writer.writerow([name, step, m['correct'], m['count'],
                             *(m['per_difficulty'][d]['correct'] for d in ('easy', 'medium', 'hard')), m['invalid']])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    plot(json.loads(a.evidence.read_text(encoding='utf-8')), a.output)


if __name__ == '__main__':
    main()
