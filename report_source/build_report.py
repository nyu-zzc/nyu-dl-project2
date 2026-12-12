"""Portable six-page report builder. Reads only collected evidence and metadata.

python build_report.py --evidence report_evidence.json --metadata metadata.json \
    --figures figures --output report.pdf
No training, inference, external data, or absolute workspace paths are required.
"""
import argparse, hashlib, json
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle

W,H=A4; M=43; CW=W-2*M
INK=colors.HexColor('#162B3D'); ACC=colors.HexColor('#177E89'); MUT=colors.HexColor('#526372'); LIGHT=colors.HexColor('#EDF3F6')
BODY=ParagraphStyle('body',fontName='Helvetica',fontSize=9.3,leading=12.8,textColor=INK,spaceAfter=7)
SMALL=ParagraphStyle('small',parent=BODY,fontSize=8,leading=10.6)
CELL=ParagraphStyle('cell',parent=SMALL,fontSize=8,leading=10)
HEAD=ParagraphStyle('head',parent=BODY,fontName='Helvetica-Bold',fontSize=13,leading=17,textColor=ACC)
TITLE=ParagraphStyle('title',parent=BODY,fontName='Helvetica-Bold',fontSize=25,leading=29)
MONO=ParagraphStyle('mono',parent=BODY,fontName='Courier',fontSize=8.5,leading=12,backColor=LIGHT,borderPadding=7)

class Report:
    def __init__(self,path,meta):
        self.c=canvas.Canvas(str(path),pagesize=A4,pageCompression=1);self.c.setTitle(meta['title']);self.c.setAuthor(meta['author']);self.meta=meta;self.page=0
    def new(self,label):
        if self.page:self.c.showPage()
        self.page+=1;self.y=H-M
        self.c.setFillColor(MUT);self.c.setFont('Helvetica',8);self.c.drawString(M,H-25,'NYU Tandon | Deep Learning F26 | Project 2')
        self.c.setStrokeColor(LIGHT);self.c.line(M,H-31,W-M,H-31)
        self.c.setFont('Helvetica',7.5);self.c.drawString(M,24,self.meta['author']);self.c.drawRightString(W-M,24,f'{self.page} / 6  |  {label}')
    def para(self,text,style=BODY,space=6):
        p=Paragraph(text,style);_,h=p.wrap(CW,1000)
        if self.y-h<45:raise ValueError(f'Page {self.page} overflow at {text[:65]} (y={self.y}, h={h})')
        p.drawOn(self.c,M,self.y-h);self.y-=h+space
    def head(self,t):self.para(t,HEAD,8)
    def table(self,rows,widths):
        data=[[Paragraph(str(v),CELL) for v in row] for row in rows]
        t=Table(data,colWidths=widths,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),LIGHT),('TEXTCOLOR',(0,0),(-1,0),INK),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,0),(-1,0),.7,ACC),('LINEBELOW',(0,1),(-1,-1),.3,LIGHT)]))
        _,h=t.wrap(CW,1000)
        if self.y-h<45:raise ValueError(f'Page{self.page} table overflow')
        t.drawOn(self.c,M,self.y-h);self.y-=h+9
    def image(self,path,height):
        self.c.drawImage(str(path),M,self.y-height,width=CW,height=height,mask='auto',preserveAspectRatio=True,anchor='c');self.y-=height+8
    def save(self):assert self.page==6;self.c.save()

def main():
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);p.add_argument('--metadata',type=Path,required=True);p.add_argument('--figures',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    e=json.loads(a.evidence.read_text());m=json.loads(a.metadata.read_text());assert e['status']=='completed' and e['final']['metrics']['correct']==291
    a.output.parent.mkdir(parents=True,exist_ok=True);r=Report(a.output,m)
    url=m.get('public_repository_url');verified=bool(m.get('public_repository_verified'))
    r.new('Task and baselines');r.para(escape(m['title']),TITLE,13);r.para('<b>'+escape(m['author'])+'</b> | Final project report',BODY,9)
    if url and verified:r.para('Public code and reproducibility: <link href="'+escape(url)+'" color="#177E89">'+escape(url)+'</link>',SMALL,12)
    else:r.para('<b>Public repository URL: PENDING.</b> This draft requires the verified public link before submission.',SMALL,12)
    r.head('Result and scope')
    r.para('A Qwen2.5-0.5B-Instruct model with 998,400 learned LoRA parameters achieved <b>291/300 (97.0%)</b> exact-match accuracy on the supplied development validation set after real GRPO training. This is six additional correct answers over the project\'s earlier 285/300 model. A fresh reload reproduced all 300 native outputs. The final method preserves a 97% self-distillation warm start through 16 GRPO updates; it does not outperform that warm start on this set.')
    r.para('The competition supplies 1,800 labeled training questions, 300 labeled validation questions and 600 unlabeled test questions, equally divided into three difficulty levels. Only the training split provides learning signals. The evaluation uses one greedy completion per problem, a fixed prompt and the supplied FINAL parser, with at most 128 new tokens. No calculator, symbolic solver, answer retrieval, external teacher, resampling, reranking or ensemble is used for predictions.')
    r.head('Required baselines and stage comparison')
    rows=[['Model / stage','Prompt; token cap','Correct / 300','Easy / medium / hard']]
    for name,protocol,n,sub in [('Frozen base','Starter; 64',139,'95 / 41 / 3'),('Supplied GRPO baseline','Starter; 64',143,'95 / 45 / 3'),('Frozen base, matched final prompt','short_eq; 128',194,'98 / 69 / 27'),('Own-teacher SFT, step 56','short_eq; 128',291,'100 / 99 / 92'),('Final: SFT + GRPO, step 16','short_eq; 128',291,'100 / 99 / 92')]:rows.append([name,protocol,f'{n} ({100*n/300:.2f}%)',sub])
    r.table(rows,[177,100,95,CW-372])
    r.para('Both first rows use unchanged starter inference. The supplied GRPO row was trained for 150 updates with group size 4, rank-8 q/v LoRA (540,672 parameters), learning rate 2e-5 and seed 42; the frozen base received no updates. Their 64-token cap and prompt differ from the final method. The third row evaluates the frozen base under the final prompt; cross-protocol differences cannot be attributed solely to GRPO.',SMALL)
    r.para('<b>Score interpretation:</b> 97% is a repeatedly reused development-set result, not a public or private Kaggle score. No online leaderboard result is claimed. The single generated 600-row submission has valid parsed integers throughout; its accuracy remains unknown.',SMALL)

    r.new('Method');r.head('1. Adaptation and train-only self-distillation')
    r.para('LoRA [1] freezes every base-model parameter. Across all 24 transformer layers, q_proj and v_proj use rank 8 with alpha 16; o_proj, gate_proj, up_proj and down_proj use rank 1 with alpha 2. Biases and all non-LoRA weights remain frozen. The saved adapter has 288 learned tensors totaling 998,400 parameters, below the 1,000,000 cap. The initialization is an earlier train-only SFT/GRPO adapter that scores 288/300, not an untouched base model.')
    r.para('The successful warm start adapts on-policy self-distillation [3]. For each training batch the current student first produces one greedy native completion. An independent, frozen copy of the same 288/300 adapter receives the same question plus its supplied training answer. It teacher-forces the identical native prefix and supplies a distribution over the full 151,936-token model vocabulary. The student receives only the original question. Incorrect native trajectories are retained; they are not treated as hard correct targets.')
    r.para('Teacher-only feedback, appended to the original training question:',SMALL,4)
    r.para('The correct final answer for this training question is {answer}. Use this answer as feedback when choosing the calculation.',MONO,12)
    r.para('<b>Objective:</b> L<sub>SFT</sub> = (1/N) sum<sub>active tokens</sub> sum<sub>v</sub> q(v) [log q(v) - log p(v)]. The temperature is 1; N is the full effective-batch completion-token count, including EOS. Prompt and padding tokens are masked. Teacher probabilities are detached; the student receives the full-vocabulary gradient. This uses final labels only, with no generated questions or solver-derived intermediate targets. It is an OPSD-inspired adaptation, not a reproduction of the paper\'s experiments.')
    r.table([['Warm-start setting','Value'],['Data / schedule','1,800 original sources, one shuffle, seed 2101'],['Batch / optimizer','16 effective, micro-batch 2; AdamW, weight decay 0, clip 1'],['Learning rate / updates','1e-5, linear decay; 113 updates, final batch of 8'],['Scheduled validation','Steps 28 / 56 / 113: 287 / 291 / 291 correct'],['Selection','Step 56: full accuracy, hard accuracy, fewer invalids, then earlier step']],[145,CW-145])
    r.head('2. Mandatory GRPO continuation')
    r.para('GRPO [2] then trains all 998,400 LoRA parameters using only question prompts and training-answer rewards. Each update samples 16 source questions with 8 completions each (128 completions), temperature 1.2, micro-batch 8, accumulation 16 and one policy update per rollout. All arms use seed 2102, a 128-token cap, clip range 0.2, gradient clipping 1 and linear learning-rate decay over 64 updates. The reference is an independent frozen copy of the selected SFT checkpoint. The winning arm uses fresh AdamW state, learning rate <b>1e-6</b> and sampled KL coefficient <b>0.02</b>.')
    r.para('Training reward: 1 for an exact answer in valid FINAL format; 0.05 for a valid but incorrect answer; 0.25 for an exact trailing integer without valid FINAL format; otherwise 0. Group-centered, standard-deviation-scaled advantages drive the usual clipped GRPO objective. Evaluation always uses the strict supplied parser; the training fallback is never used to repair predictions.',SMALL)

    r.new('Controlled experiments');r.head('Seven completed continuation arms; all 21 scheduled results')
    r.para('The older fresh-AdamW GRPO continuation at 1e-5 scored 289 / 287 / 288 at updates 16 / 32 / 64, falling below its 291/300 SFT initialization. Seven subsequent arms tested retention. All start from the same SFT56 adapter and share the source schedule, seed, prompt, G=8 and 64-update budget. Their online sampled trajectories can diverge after parameter updates; matching a seed does not guarantee stepwise identical samples.')
    descriptions={'dense_l1':'AdamW 1e-5; dense KL weight 1 + sampled beta .02','dense_l10':'AdamW 1e-5; dense KL weight 10 + sampled beta .02','sampled_b102':'AdamW 1e-5; sampled beta 1.02, no dense loss','moment_handoff':'AdamW 1e-5; transfer SFT56 m, v and step','joint_handoff_dense':'State transfer plus dense KL 10, beta .02','sgd_matched':'Plain SGD; first-step norm calibrated to AdamW 1e-6','adam_small':'Fresh AdamW 1e-6; beta .02; no added dense loss'}
    rows=[['Arm / intervention','16','32','64','64-step time (s)']]
    for x in e['arms']:rows.append([descriptions[x['id']],*[str(v['correct']) for v in x['validation']],f"{x['training_seconds']:.3f}"])
    r.table(rows,[292,30,30,30,CW-382])
    r.para('Every score is correct answers out of 300, using the same fixed greedy protocol. These seven runs contribute 448 optimizer updates and 21 complete validation evaluations. Each is one seed; the table is an exploratory comparison without significance claims. Times cover the complete 64-update training stage, including its recorded instrumentation, but not validation or earlier training.',SMALL)
    r.head('What the controlled variants establish')
    r.para('<b>Dense versus sampled regularization.</b> Full-vocabulary forward KL uses the same sampled prefixes, temperature 1.2 and per-sequence token mean as GRPO; no T-squared multiplier is applied. The SFT56 reference is frozen. Dense weight 1 plus sampled beta .02 is contrasted with sampled beta 1.02; weight 10 is a stronger, unmatched intervention. The best dense arm reaches 290, so denser regularization alone did not retain 291 here.')
    r.para('<b>Optimizer history and update scale.</b> State transfer moves SFT56 Adam moments and step by exact parameter name but keeps a new GRPO scheduler. The joint arm combines it with dense KL. Both remain below 291. Plain SGD was motivated by [4], but performed worse in this local LoRA setting. Its initial learning rate 0.0126156406 was calibrated once from the actual first clipped training gradient against a CPU fresh-AdamW 1e-6 update. Only the first update norm is matched; neither direction nor the full 64-step path is matched.')
    r.para('<b>Selected outcome.</b> Fresh AdamW at 1e-6 retains 291 at step 16, then scores 289 and 290 later. The complete 64-update run was executed; the delivered adapter is checkpoint 16. The result supports conservative early continuation in this experiment, not a general claim that smaller learning rates always improve GRPO. It matches SFT56 rather than adding further validation gains.')

    r.new('Training signal and cost');r.head('Actual training rewards and checkpoint behavior')
    r.image(a.figures/'reward_curves.png',CW*3.55/7.2)
    r.para('<b>Figure 1.</b> (a) Recorded training reward for all seven arms, shown as non-overlapping four-update means; each plotted value averages rewards from 512 sampled completions. All 448 original rollout records are retained in the source data. (b) All 21 scheduled exact-match validation counts. The dashed line marks the SFT initialization (291). One seed per arm; no uncertainty bands or inferential test. Training reward is not greedy validation accuracy, and each arm samples from its own evolving policy.',SMALL)
    r.head('Measured compute and supervision')
    t=e['totals'];r.para(f"All runs used an <b>{escape(e['gpu'])}</b>. The seven continuation arms consumed {t['new_training_seconds']:,.3f} seconds ({t['new_training_seconds']/60:.2f} minutes) of measured stage time, generating {t['new_generated_completions']:,} completions and {t['new_generated_tokens']:,} native completion tokens. Each arm visited 1,024 distinct training sources over 64 updates. There was no adaptive addition of training examples or use of validation labels in rewards.")
    r.table([['Stage / accounting boundary','Measured time'],['Supplied GRPO starter (150 updates)','187.782 s'],['Self-distillation warm start (all 113 updates)',f"{e['sft']['training_seconds']:.3f} s"],['Historical AdamW 1e-5 GRPO control (64 updates)',f"{e['historical_grpo']['training_seconds']:.3f} s"],['Winning AdamW 1e-6 arm (all 64 updates)',f"{e['arms'][-1]['training_seconds']:.3f} s"],['Failed device-compatibility attempt, before first update','24.661 s; 0 updates; 128 completions']],[365,CW-365])
    r.para('These are stage timings, not total project cost from the pretrained base, and the 64-update winning-arm time is not an independently timed 16-update run. The failed attempt generated 3,297 tokens before an Adam-state device assertion; its evidence is preserved and excluded from successful-update counts. The correction changed accepted step-counter devices, not the training recipe. Dense-loss diagnostic probes added 640 component backward passes across four arms; these were not extra optimizer updates. The winning arm peaked at 5.847 GiB allocated CUDA memory.',SMALL)
    r.head('Where the self-distillation signal acted')
    r.para('Across 43,320 native completion tokens in the warm-start run, 95.32% of recorded forward-KL mass occurs before the FINAL marker; 3.12% occurs on FINAL/EOS and 1.56% has an unlocated boundary. Teacher/student top-1 disagreement occurs at 160 tokens, 155 before FINAL. This is consistent with supervision acting on reasoning prefixes, not solely on final-answer copying. It does not establish correct internal arithmetic or identify a learned carry mechanism. Full probability vectors were not archived; independent audits verify saved reductions and frozen-source mathematics, not a second full-vocabulary recomputation.',SMALL)

    r.new('Native-output analysis');r.head('Representative successes and remaining failures')
    r.para('These are unedited greedy validation outputs from the delivered adapter. The reference column uses the supplied validation answer only. No expressions were solved to create training targets, and no output was corrected after generation. Cases were chosen to illustrate two retained repairs and two persistent numerical errors; they are not an unbiased sample of all questions.')
    ex={x['id']:x for x in e['final']['examples']}
    for ident,title in [('validation_0003','Retained repair: 66 * 78 - 26'),('validation_0156','Retained repair: 31 * 67 - 32'),('validation_0065','Remaining error: 63 * 73 - 16'),('validation_0095','Remaining error: 57 * 79 - 22')]:
        x=ex[ident];r.para('<b>'+title+'</b> <font color="#526372">('+ident+')</font>',BODY,5)
        r.para(escape(x['generated_text']).replace('\n','<br/>'),MONO,9)
        r.para(f"Supplied answer: <b>{x['reference_answer']}</b>. Parsed output: <b>{x['parsed_answer']}</b>. Valid FINAL format; {x['completion_tokens_including_eos']} native tokens including EOS. "+('Exact match.' if x['correct'] else 'Incorrect final integer; the model repeats its displayed terminal value consistently.'),SMALL,13)
    r.head('Observed improvements and limitations')
    r.para('Relative to the earlier selected 289/300 GRPO model, the final adapter repairs validation_0003 and validation_0156 with no new regression. Relative to the 288/300 pre-distillation initialization, SFT56 and the final model retain three additional correct answers. All 300 final texts and associated native record fields match SFT56, although the adapter tensors changed through real GRPO updates.')
    r.para('The remaining nine errors comprise one medium and eight hard questions; all have valid FINAL format. Higher-order numerical mistakes persist in multiplication-containing expressions. The examples show consistent copying of an erroneous displayed result into FINAL; they do not prove the model\'s internal arithmetic process or identify a particular circuit failure. A low invalid-format rate is therefore insufficient evidence of reliable calculation.')
    r.para('The validation set has been reused over many development rounds. Checkpoint selection and method design can overfit it even without training on its labels. No independent held-out validation set, multi-seed confidence interval or hidden-test accuracy is available. The later checkpoints\' decline also limits any claim of stable long-horizon retention.',SMALL)

    r.new('Reproducibility and references');r.head('Reproducible final inference and provenance')
    r.para('The delivered adapter is checkpoint 16 of the completed AdamW 1e-6 GRPO run, initialized from self-distillation checkpoint 56. Base revision: <font face="Courier">7ae557604adf67be50417f59c2c2f167def9a775</font>. Base weights remain frozen. The adapter, exact inference script, training code, dependency pins, notebook and submitted CSV accompany this report; historical manifests and source hashes document earlier stages.')
    r.para('Fixed question-only prompt:',SMALL,3)
    r.para('Calculate {expression}. Show the intermediate arithmetic using equations only, then repeat the answer on a separate line as FINAL: &lt;integer&gt;. No prose.',MONO,11)
    r.para('Inference uses the Qwen chat template without a system message, greedy decoding, one beam, one returned sequence, repetition penalty 1, batch size 8, seed 42 and at most 128 new tokens. The supplied parser requires exactly one FINAL marker and a final nonempty line matching FINAL: followed by a signed integer of at most six digits. Invalid parses are not repaired. IDs and difficulty labels do not condition the prompt.')
    r.para('A separate reload first reproduced 291/300 with all nine native record fields identical to the selected validation run. Only after that check completed did one test-generation invocation create 600 predictions and a two-column id,answer CSV. All IDs/order and parsed integers were checked; there were zero invalid answers, retries, resamples or post-hoc answer changes. No Kaggle upload or leaderboard score is asserted in this report.')
    r.table([['Artifact / environment','Identifier'],['Final adapter weights SHA-256','b5300b65e44926ed57ac11ecb34e3b2d02ac80bf9bdad71f8c0c88fc3e6fecf6'],['Validation prediction SHA-256','49ce53715380662bcdd3cd686fb6576efbe145013b032793566014497d29657a'],['Pinned runtime','Python 3.12.10; PyTorch 2.8.0+cu128; Transformers 4.52.4; PEFT 0.15.2; TRL 0.18.1; Accelerate 1.7.0']],[139,CW-139])
    r.head('Use of coding assistants')
    r.para('OpenAI Codex assisted with literature review, code implementation, experiment orchestration, independent evidence checks and report preparation. It did not supply external-model training answers, solver-derived process labels or test predictions. All learned targets/rewards use the provided training data or distributions from the permitted frozen Qwen adapter. Generated calculations and final predictions come from the trained Qwen model.',SMALL)
    r.head('References')
    for x in e['references']:
        r.para(f"[{x['id']}] {escape(x['authors'])} {escape(x['title'])} ({x['year']}). <link href=\"{x['url']}\" color=\"#177E89\">{x['url']}</link>",SMALL,5)
    r.para('References motivate LoRA, GRPO, own-teacher distillation and the optimizer comparison. Their larger-model results are not evidence that these adaptations must work on this 0.5B task. The local measured results above determine the final selection.',SMALL)
    r.save()
    receipt={'status':'completed','pages':6,'author':m['author'],'public_repository_url':url,'public_repository_verified':verified,'submission_metadata_complete':bool(url and verified),'pdf_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),'evidence_sha256':hashlib.sha256(a.evidence.read_bytes()).hexdigest(),'metadata_sha256':hashlib.sha256(a.metadata.read_bytes()).hexdigest(),'builder_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'gpu_or_inference_used':False,'visual_review':'pending'}
    a.output.with_suffix('.build.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
if __name__=='__main__':main()
