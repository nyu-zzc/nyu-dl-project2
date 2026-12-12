"""Seven-page course report from verified completed evidence. No model execution."""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle

W, H = A4
M = 43
CW = W - 2 * M
INK, ACC, MUT, LIGHT = [colors.HexColor(x) for x in ('#162B3D', '#177E89', '#526372', '#EDF3F6')]
BODY = ParagraphStyle('body', fontName='Helvetica', fontSize=9.3, leading=12.8, textColor=INK)
SMALL = ParagraphStyle('small', parent=BODY, fontSize=8, leading=10.6)
CELL = ParagraphStyle('cell', parent=SMALL, fontSize=8, leading=10)
HEAD = ParagraphStyle('head', parent=BODY, fontName='Helvetica-Bold', fontSize=13, leading=17, textColor=ACC)
TITLE = ParagraphStyle('title', parent=BODY, fontName='Helvetica-Bold', fontSize=24, leading=28)
MONO = ParagraphStyle('mono', parent=BODY, fontName='Courier', fontSize=8, leading=10.5, backColor=LIGHT, borderPadding=6)


class Report:
    def __init__(self, path, metadata):
        self.c = canvas.Canvas(str(path), pagesize=A4, pageCompression=1)
        self.c.setTitle(metadata['title'])
        self.c.setAuthor(metadata['author'])
        self.meta, self.page = metadata, 0

    def new(self, label):
        if self.page:
            self.c.showPage()
        self.page += 1
        self.y = H - M
        self.c.setFillColor(MUT)
        self.c.setFont('Helvetica', 8)
        self.c.drawString(M, H - 25, 'NYU Tandon | Deep Learning F26 | Project 2')
        self.c.setStrokeColor(LIGHT)
        self.c.line(M, H - 31, W - M, H - 31)
        self.c.setFont('Helvetica', 7.5)
        self.c.drawString(M, 24, self.meta['author'])
        self.c.drawRightString(W - M, 24, f'{self.page} / 7  |  {label}')

    def para(self, text, style=BODY, space=7):
        p = Paragraph(text, style)
        _, height = p.wrap(CW, 2000)
        if self.y - height < 45:
            raise ValueError(f'Page {self.page} overflow: {text[:65]}')
        p.drawOn(self.c, M, self.y - height)
        self.y -= height + space

    def head(self, text):
        self.para(text, HEAD, 9)

    def table(self, rows, widths):
        t = Table([[Paragraph(str(x), CELL) for x in row] for row in rows], colWidths=widths)
        t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), LIGHT), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                               ('LEFTPADDING', (0, 0), (-1, -1), 6), ('RIGHTPADDING', (0, 0), (-1, -1), 6),
                               ('TOPPADDING', (0, 0), (-1, -1), 5), ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
                               ('LINEBELOW', (0, 0), (-1, 0), .7, ACC), ('LINEBELOW', (0, 1), (-1, -1), .3, LIGHT)]))
        _, height = t.wrap(CW, 2000)
        if self.y - height < 45:
            raise ValueError(f'Table overflows page {self.page}')
        t.drawOn(self.c, M, self.y - height)
        self.y -= height + 10

    def image(self, path, height):
        if self.y - height < 45:
            raise ValueError('Figure overflow')
        self.c.drawImage(str(path), M, self.y - height, width=CW, height=height,
                         mask='auto', preserveAspectRatio=True, anchor='c')
        self.y -= height + 8

    def save(self):
        if self.page != 7:
            raise ValueError('Report must have exactly seven pages')
        self.c.save()


def short_metrics(m):
    return [f"{m['correct']}/300 ({m['correct']/3:.2f}%)",
            ' / '.join(str(m['per_difficulty'][d]['correct']) for d in ('easy', 'medium', 'hard')),
            str(m['invalid'])]


def validate_evidence(e):
    if e.get('status') != 'completed' or e.get('passed') is not True:
        raise ValueError('Verified completed evidence required')
    if len(e['sft']) != 3 or [x['step'] for x in e['grpo']['validation']] != [50, 100, 150, 200, 250, 300]:
        raise ValueError('Incomplete scheduled evaluations')
    if e['grpo']['completed_steps'] != 300 or len(e['grpo']['rewards']) != 300:
        raise ValueError('Incomplete GRPO training evidence')
    if e['final']['saved_lora_parameters'] != 995328:
        raise ValueError('Unexpected adapter')
    if e['final']['metrics']['count'] != 300 or e['final']['step'] not in [50, 100, 150, 200, 250, 300]:
        raise ValueError('Final must be a declared fully evaluated GRPO checkpoint')


def build(e, meta, figures, output):
    validate_evidence(e)
    if meta['author'] != 'Zicheng Zhou' or not meta['public_repository_url'].startswith('https://github.com/'):
        raise ValueError('Author/public repository metadata missing')
    output.parent.mkdir(parents=True, exist_ok=True)
    r = Report(output, meta)
    final, sft3, total = e['final'], e['sft'][-1], e['totals']
    fm, sm = final['metrics'], sft3['validation']['metrics']
    url = escape(meta['public_repository_url'])
    r.new('Task and results')
    r.para(escape(meta['title']), TITLE, 13)
    r.para('<b>Zicheng Zhou</b> | Final project report', BODY, 10)
    r.para(f'Public code: <link href="{url}" color="#177E89">{url}</link>', SMALL, 14)
    r.head('Measured outcome')
    r.para(f"The selected Qwen2.5-0.5B-Instruct LoRA adapter achieves <b>{fm['correct']}/300 ({fm['correct']/3:.2f}%)</b> exact-match accuracy on the supplied development validation set. It is checkpoint <b>{final['step']}</b> of a completed 300-update GRPO run, following three rounds of train-only rejection self-distillation. The saved adapter contains <b>995,328</b> learned parameters. This is an implementation and local evaluation of an adapted public recipe [3], not a claim of a new algorithm.")
    r.para('The official splits contain 1,800 labeled training questions, 300 labeled validation questions and 600 unlabeled test questions. Learning signals use only the original training questions and provided final answers. The final protocol uses the same six fixed own-model demonstrations for every input, one greedy completion, at most 128 new tokens, repetition penalty 1.1 inherited from the pinned base, and the supplied FINAL parser. No calculator, external teacher, answer retrieval, resampling, reranking or ensemble is used at inference.')
    r.head('Required baselines and final comparison')
    rows = [['Stage', 'Prompt / cap', 'Overall', 'Easy / medium / hard']]
    for x in e['baselines']:
        m = x['metrics_recomputed_from_saved_native_text']
        rows.append(['Frozen base' if x['name'].startswith('frozen') else 'Supplied GRPO, 150 updates', 'Starter / 64',
                     f"{m['correct']}/300 ({m['correct']/3:.2f}%)", ' / '.join(str(m['per_difficulty_correct'][d]) for d in ('easy', 'medium', 'hard'))])
    for label, m in [('Frozen base, same prompt', e['base']['metrics']), ('SFT3 only', sm), (f"Final GRPO, update {final['step']}", fm)]:
        rows.append([label, 'Six examples / 128', short_metrics(m)[0], short_metrics(m)[1]])
    r.table(rows, [167, 112, 112, CW - 391])
    r.para('All rows are actual own-project runs. The supplied GRPO baseline used q/v rank 8 (540,672 parameters), G=4, 150 updates, learning rate 2e-5 and seed 42. The first two rows have a different prompt and 64-token limit; their differences from the new method are <b>not a controlled training-only comparison</b>. Each difficulty column has 100 questions.', SMALL)
    kaggle = meta['kaggle']
    if kaggle['status'] == 'pending':
        r.para('<b>Kaggle score: pending.</b> The percentage above is development validation, not online test accuracy. The user previously reported approximately 93% for the earlier file named submission_97; that filename reflected its old development result. It does not establish the score of this new adapter.', SMALL)
    else:
        if kaggle['status'] != 'user_reported' or not kaggle.get('source') or kaggle.get('score') is None:
            raise ValueError('Online score requires an explicit user-reported source')
        r.para(f"<b>Kaggle score (user reported): {escape(str(kaggle['score']))}.</b> Source: {escape(kaggle['source'])}. This is distinct from development validation.", SMALL)

    r.new('Model and fixed demonstrations')
    r.head('1. Frozen base and low-rank adaptation')
    r.para('LoRA [1] freezes the pretrained model and learns low-rank update matrices. Across all 24 transformer layers, q_proj, v_proj and o_proj use rank 4 with alpha 16; up_proj and down_proj use rank 2 with alpha 8. No gate-projection adapter, bias or other base parameter is trained. There are 240 saved LoRA tensors and 995,328 learned scalar parameters, below the 1,000,000 limit. The base revision and every required model/tokenizer file are hash-pinned.')
    r.table([['Modules per layer', 'Rank / alpha', 'Parameters, all 24 layers'],
             ['q_proj and o_proj', '4 / 16', '344,064'], ['v_proj', '4 / 16', '98,304'],
             ['up_proj and down_proj', '2 / 8', '552,960'], ['Total', '240 tensors', '995,328']], [225, 105, CW - 330])
    r.head('2. Six fixed, traceable own-model examples')
    r.para('The system instruction and recipe were adapted from the pinned public source [3]. Its demonstration answers were not imported. Our six examples come from earlier native generations by our own permitted Qwen model on official training questions; each final answer matches the provided train label. Every input gets the same separate user/assistant demonstration turns followed by the target user question. There is no query-dependent retrieval, difficulty routing or validation-based example selection.')
    rows = [['Official training source', 'Expression', 'Formatting']]
    for shot in e['prompt']['shots']:
        rows.append([shot['source_id'], escape(shot['expression']), 'Structural projection' if shot['reformatted'] else 'Native text unchanged'])
    r.table(rows, [135, 145, CW - 280])
    r.para('Three chained traces are projected into one equation per line. This transformation copies literal spans and repeated operands already present in the native text; it does not evaluate expressions, create intermediate numerical targets or assert process correctness. The original full raw file, token identifiers, source indices and projection mappings remain available as provenance.', SMALL)
    example = next(x for x in e['prompt']['shots'] if x['source_id'] == 'train_0012')
    r.para('<b>Example of the recorded structural projection (train_0012)</b>', SMALL, 5)
    r.para('Native: ' + escape(example['native_text']).replace('\n', '<br/>') + '<br/><br/>Prompt: ' + escape(example['prompt_text']).replace('\n', '<br/>'), MONO, 10)
    r.para('All 2,700 official input prompts were tokenized during portability checks: 382-387 tokens, below the fixed 512-token cap, with no truncation. Test prompt tokenization does not reveal or evaluate test answers. The generator still emits only one completion per evaluation input.', SMALL)

    r.new('Training recipe')
    r.head('3. Cumulative rejection self-distillation')
    r.para('Each collection samples eight native completions for every one of the 1,800 original training sources. Round 1 uses the frozen base at temperature 0.8 (seed 43); rounds 2 and 3 use the preceding own SFT model at temperature 1.0 (seeds 44 and 45). Only trajectories with an exactly correct provided final answer pass rejection. The reference CLEAN and canonical filters screen textual structure; they are not arithmetic solvers or process-label checkers.')
    r.para('Correct traces accumulate across rounds, are deduplicated by expression and text, and are sorted before seeded selection. Random(42) shuffles each pool and keeps at most three traces per question; the same RNG continues into epoch shuffles. Every SFT round starts from a fresh copy of the prescribed base with new LoRA parameters, then trains on its cumulative pool. It does not resume the previous round\'s adapter. This distinction makes the teacher/corpus lineage explicit.')
    r.para('<b>SFT objective:</b> mean negative log likelihood over all completion tokens, including EOS. Prompt and padding positions are masked. Each effective batch of 32 uses micro-batches of 8, with the summed completion loss divided by the full effective-batch active-token count; the last partial batch uses its actual denominator. Training lasts four epochs, AdamW at 2e-4, zero weight decay, gradient clipping 1, cosine decay and 5% warmup (integer warmup steps). Boundary whitespace is stripped before retokenization; internal native reasoning is not rewritten.')
    r.head('4. Variance-weighted, shaped-reward GRPO')
    r.para('GRPO [2] begins from SFT3. An additional train-only eight-sample collection from that same adapter (seed 52) estimates p, the exact-final success rate for each source. Fixed sampling weights are w = max(0.15, 2 sqrt(p(1-p))). Random(42) samples 2,400 source groups with replacement, giving eight groups per update. The floor retains support for all training sources. This favors intermediate success rates without consulting validation or test labels.')
    r.para('<b>Reward:</b> 1 for an exact parsed answer, 0 for invalid FINAL format, otherwise 0.1 + 0.2 max(0, 1 - |prediction - provided answer| / max(|provided answer|, 1)). Near-answer shaping uses the supplied training label, not a newly computed expression target. Evaluation ignores shaping and uses strict exact match only.')
    r.table([['GRPO setting', 'Executed value'], ['Updates / save and validate', '300 / every 50 updates'],
             ['Groups / group size / global completions', '8 / 16 / 128 per update'], ['Micro-batch / accumulation / reuse', '8 / 16 / one update per fresh rollout'],
             ['AdamW / schedule / seed', '2e-5; cosine, 5% warmup; 42'], ['Temperature / maximum completion', '1.0 / 128 tokens'],
             ['GRPO repetition penalty / EOS', '1.0 / 151645'],
             ['KL coefficient / gradient clipping', '0 (no reference model used) / 1'], ['Policy objective', 'Unchanged installed TRL 0.18.1 GRPO; group-standardized advantages']], [225, CW - 225])
    r.para('The group-relative clipped policy objective uses the standard per-completion token mean. Each native completion is consumed once through TRL\'s buffered micro-batches. Collection and all R18 greedy evaluations inherit repetition penalty 1.1 and dual EOS 151645/151643; TRL GRPO sampling uses repetition penalty 1.0 and EOS 151645. Thus training and evaluation do not share every decoding parameter. This reference-as-implemented difference was not separately ablated and is not evidence of the cause of any score gap.', SMALL)

    r.new('Ablations and checkpoint selection')
    r.head('All scheduled stage and checkpoint results')
    rows = [['Stage', 'Updates', 'Overall exact match', 'Easy / medium / hard', 'Invalid']]
    rows.append(['Same-prompt frozen base', '0', *short_metrics(e['base']['metrics'])])
    for x in e['sft']:
        rows.append([f"SFT round {x['round']} only", str(x['completed_steps']), *short_metrics(x['validation']['metrics'])])
    for x in e['grpo']['validation']:
        rows.append([f"GRPO checkpoint {x['step']}" + (' (selected)' if x['step'] == final['step'] else ''), str(x['step']), *short_metrics(x['metrics'])])
    r.table(rows, [151, 48, 118, 145, CW - 462])
    r.head('What the comparisons do and do not establish')
    r.para(f"<b>SFT-only versus the GRPO stage.</b> The same prompt and greedy parser evaluate SFT3 at {sm['correct']}/300 and the selected GRPO checkpoint at {fm['correct']}/300. Relative to SFT3, the final model fixes {len(e['comparisons'][0]['fixed_ids'])} questions and regresses on {len(e['comparisons'][0]['regressed_ids'])}. This is a stage ablation: it measures the observed continuation outcome on this set; it does not isolate sampling weights, shaped reward and optimizer settings individually.")
    r.para('<b>Number of distillation rounds.</b> All three SFT rounds use the same architecture, prompt, optimizer recipe, four-epoch budget and decoding protocol, while the number of cumulative own-teacher collections varies. This is a controlled recipe variation with an explicit <b>compute and data confound</b>: later rounds have different teachers, more accepted traces and more optimizer updates. It is not a matched-compute causal estimate of round count alone.')
    r.para('Only post-GRPO checkpoints are eligible for the final adapter. All six declared checkpoints were evaluated before selection. The ordering is highest total correct, then highest hard correct, then fewer invalid outputs, then earlier update. SFT-only models remain separately reported even if they score higher. Intermediate measurements are never substituted for completed GRPO results.')
    r.para('This project repeatedly used the same 300-question development set across earlier experiments. A selected maximum can be optimistic, and this run has only one seed. The new online result is therefore required to assess generalization; neither a strong validation score nor a discrepancy with an older online score identifies a unique failure mechanism. No test label or test-output quality assessment was used to choose these checkpoints.', SMALL)

    r.new('Training signals and compute')
    r.head('Recorded rewards, all validations and measured cost')
    r.image(figures / 'reward_curves.png', 355)
    r.para('<b>Figure 1.</b> (a) All 300 mean shaped training rewards (gray), plus non-overlapping five-update means (teal; 640 completions per mean). (b) All six scheduled greedy validation counts and the SFT3 reference. (c) Same-prompt stage results. Raw source values accompany the figure. Training reward is not greedy accuracy. One seed; no uncertainty band or significance test. Stage comparisons change compute and, for SFT rounds, teacher/corpus.', SMALL)
    rows = [['Completed stage', 'Updates / native samples', 'Measured seconds']]
    for x in e['sft']:
        rows.append([f"SFT{x['round']}: {x['plan']['examples']:,} traces / {x['plan']['unique_sources']:,} sources", str(x['completed_steps']), f"{x['training_seconds']:.2f}"])
    rows += [['Four train-only collections', f"{total['collection_completions']:,} samples", f"{total['collection_seconds']:.2f}"],
             ['Full GRPO run', f"300 / {e['grpo']['totals']['generated_completions']:,}", f"{e['grpo']['training_seconds']:.2f}"],
             ['Ten complete validation runs', '3,000 predictions', f"{total['validation_seconds']:.2f}"]]
    r.table(rows, [269, 126, CW - 395])
    r.para(f"GPU: <b>{escape(e['grpo']['gpu'])}</b>. The logged SFT/GRPO optimization phases total {total['successful_optimizer_updates']:,} successful updates and {total['training_seconds']:.2f} seconds. This excludes the separately listed teacher collections ({total['collection_seconds']:.2f} s) and validation ({total['validation_seconds']:.2f} s). Collections generated {total['collection_tokens']:,} tokens; GRPO generated {e['grpo']['totals']['generated_tokens']:,}. Full-run GRPO peak allocated memory was {e['grpo']['peak_allocated_gib']:.3f} GiB. Startup, earlier demo ancestry, unsuccessful setup and the wider prior search are excluded. Pipeline elapsed time is not used as an end-to-end cost because some completed stages were reused. The selected checkpoint is not a separately timed short run.", SMALL)

    r.new('Native-output analysis')
    r.head('Representative successes and failures')
    r.para('The following outputs are copied verbatim from saved greedy validation records. Reference answers are the supplied labels. Display selection is deterministic: first SFT3-to-GRPO repairs, then hard correct cases, then final failures by file order. The cases illustrate behavior rather than estimate its frequency. No displayed expression was evaluated to generate a training target.')
    if fm['correct'] == 300:
        r.para('<b>No final failure was observed on these reused 300 validation questions.</b> The failure examples below, if present, are explicitly labeled earlier SFT1 outputs. They are not failures of the final adapter, and perfect development performance would not establish perfect test generalization.', SMALL)
    for example in final['examples']:
        pred = example['prediction']
        r.para(f"<b>{escape(example['kind'].capitalize())}: {escape(pred['expression'])}</b> ({escape(pred['id'])})<br/>Stage: {escape(example['stage'])}; provided answer {pred['reference_answer']}; parsed answer {pred['parsed_answer']}.", SMALL, 5)
        r.para(escape(pred['generated_text']).replace('\n', '<br/>'), MONO, 14)
    if len(final['examples']) < 4:
        r.para('Fewer than four cases are shown because the corresponding observed category was unavailable. No synthetic example was added.', SMALL)
    r.para('Exact final-answer agreement does not prove every intermediate equation or latent reasoning step correct. The evidence supports end-to-end parser accuracy only. The fixed demonstration projections and training-trace filters likewise provide no process-verification guarantee.', SMALL)

    r.new('Reproducibility, limitations and references')
    r.head('Reproduction and attribution')
    r.para('The accompanying candidate package keeps the original adapter weights, configuration, inference code and original provenance metadata. Portable prompt metadata changes only source-file paths to the bundled own native demonstration evidence; derived runtime checkpoint metadata changes its prompt hash accordingly. The translation receipt checks the six messages and all official input token IDs are identical. The original metadata remain preserved, rather than silently weakening their checks.')
    r.para('Use the pinned Qwen base and dependency versions recorded in the manifest. The package CPU verifier checks member hashes; optional tokenizer-only verification checks the relocated prompt. The training runner prints the serial plan by default and needs an explicit execution flag for GPU work. It retrains the three fresh-base SFT rounds and GRPO from own generated corpora; it reuses the fixed earlier own-model demonstrations rather than regenerating their full earlier ancestry. Relocated GPU replay has not been rerun during packaging.')
    r.para('Package verification (CPU only):', SMALL, 4)
    r.para('python model/verify_package.py --verify model', MONO, 10)
    r.para('TA inference on a new CSV (one command, wrapped below; run from the upload-package root):', SMALL, 4)
    r.para(f"python predict.py --model /path/to/pinned_base<br/>  --data /path/to/any_questions.csv --prompt model/prompt_local.json<br/>  --adapter model/checkpoints/checkpoint-{final['step']}<br/>  --output /path/to/new_predictions", MONO, 10)
    r.para('The separate root predict.py accepts arbitrary nonempty CSVs with unique id and expression fields; it does not require a known test-file hash. It uses the fixed prompt, greedy 128-token generation and official parser. The original infer_fixed.py remains preserved as the historical official-split evaluation entrypoint. The general CSV wrapper is a separate delivery entrypoint, not a silently changed historical source.', SMALL)
    r.para('Training plan (one wrapped command; paths are user-supplied; add --execute only to train):', SMALL, 4)
    r.para('python model/run_pipeline.py --model /path/to/base<br/>  --train /data/train.csv --validation /data/validation.csv<br/>  --prompt model/prompt_local.json --runs /new/runs --micro-batch 8', MONO, 10)
    r.para('The evidence notebook executes only CPU reads and summaries of saved artifacts. Its recorded outputs are not simulated training cells. The reward image and exact metrics derive from the same hash-bound evidence JSON. Report construction does not generate a test CSV; test inference, if separately executed for delivery, uses the fixed single-completion protocol and preserves invalid parser outputs faithfully.', SMALL)
    r.head('Practical lessons and limitations')
    r.para('The recipe concentrates on output structure and repeated train-only rejection sampling, then applies the required GRPO stage. Its advantages are a transparent data lineage, fixed prompt and small trainable footprint. Costs include four full sampling collections, long demonstration prompts and potentially redundant accepted traces. Near-answer shaping can reward numerically close wrong answers; final correctness does not validate intermediate work. Improvements cannot be credited to GRPO alone or claimed to reproduce the external author\'s benchmark results.')
    r.para('<b>Assistance and source attribution.</b> The implementation adapts the public code in [3] at the exact commit below. Only source and recipe were consulted; external adapters, predictions, submission files and training CSVs were not used. Our demonstrations and training traces are from our own permitted model on official train questions. Code implementation, debugging, audit tooling and report preparation were assisted by OpenAI Codex. Saved native outputs and measured scores are experimental artifacts, not language-model-authored results.', SMALL)
    r.head('References')
    r.para('[1] Hu, E. J. et al. <i>LoRA: Low-Rank Adaptation of Large Language Models</i> (2021). <link href="https://arxiv.org/abs/2106.09685">arxiv.org/abs/2106.09685</link>. Low-rank parameter adaptation.', SMALL)
    r.para('[2] Shao, Z. et al. <i>DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models</i> (2024). <link href="https://arxiv.org/abs/2402.03300">arxiv.org/abs/2402.03300</link>. GRPO background; this project does not reproduce its pretraining/data pipeline.', SMALL)
    r.para('[3] Verma, A. <i>grpo-arithmetic-lora</i>, pinned source commit <font face="Courier">d759a3d99a7a93ccb38744dfc92651515af0e5f1</font>. <link href="' + escape(meta['method_reference_url']) + '">github.com/adhyayanverma/grpo-arithmetic-lora</link>. Direct recipe/code source; own-data adaptation described above.', SMALL)
    r.para('[4] NYU Deep Learning F26, Project 2 handout and supplied starter code. Official dataset, parser, baseline and submission/report requirements. The handout and source hashes are retained in project provenance.', SMALL)
    r.save()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence', type=Path, required=True)
    p.add_argument('--metadata', type=Path, required=True)
    p.add_argument('--figures', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    build(json.loads(a.evidence.read_text(encoding='utf-8')), json.loads(a.metadata.read_text(encoding='utf-8')), a.figures, a.output)


if __name__ == '__main__':
    main()
