"""Read-only extraction of existing run evidence; never loads a model."""
import argparse, csv, hashlib, json
from pathlib import Path

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def jsonl(p): return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    w=a.workspace/'work'; evidence={}
    def bind(p):
        evidence[p.relative_to(a.workspace).as_posix()]={'sha256':sha(p),'bytes':p.stat().st_size}
        return read(p)
    audit=bind(w/'upload97_audit/requirements_and_baselines.json')
    baselines=[{k:v for k,v in b.items() if k not in ['source']} for b in audit['baselines']]
    arms=[]
    specs=[(14,'dense_l1','Dense KL 1'),(14,'dense_l10','Dense KL 10'),(14,'sampled_b102','Sampled KL 1.02'),(15,'moment_handoff','Adam state transfer'),(16,'joint_handoff_dense','State + dense KL 10'),(17,'sgd_matched','Matched first-step SGD'),(17,'adam_small','AdamW 1e-6 (final)')]
    allroll=[]
    for rnd,name,label in specs:
        base=w/f'round{rnd}'/'runs'/name;m=bind(base/'manifest.json');assert m['status']=='completed' and m['completed_steps']==64
        logs=jsonl(base/'rollouts.jsonl');evidence[(base/'rollouts.jsonl').relative_to(a.workspace).as_posix()]={'sha256':sha(base/'rollouts.jsonl'),'bytes':(base/'rollouts.jsonl').stat().st_size}
        assert len(logs)==64
        vals=[]
        for step in [16,32,64]:
            q=bind(base/f'validation-{step}'/'metrics.json');assert q['count']==300
            vals.append({'step':step,'correct':q['correct'],'per_difficulty':q['per_difficulty'],'invalid':300-q['valid_format']})
        arms.append({'id':name,'label':label,'round':rnd,'training_seconds':m['training_seconds'],'peak_allocated_gib':m['peak_allocated_gib'],'totals':m['totals'],'actual_initial_lr':m.get('actual_initial_lr',m['arguments']['lr']),'validation':vals,'diagnostic_component_backward_passes':m.get('diagnostic_component_backward_passes',0)})
        for i,x in enumerate(logs,1): allroll.append({'arm':name,'label':label,'step':i,'mean_reward':x['mean_reward'],'zero_reward_std_groups':x['zero_reward_std_groups'],'mixed_correctness_groups':x['mixed_correctness_groups'],'generated_completion_tokens':x['generated_completion_tokens']})
    sftbase=w/'round13/runs/privileged_sft';sft=bind(sftbase/'manifest.json');assert sft['status']=='completed'
    sftvals=[{'step':i,**bind(sftbase/f'validation-{i}'/'metrics.json')} for i in [28,56,113]]
    oldbase=w/'round13/runs/privileged_sft_grpo';old=bind(oldbase/'manifest.json')
    oldvals=[{'step':i,**bind(oldbase/f'validation-{i}'/'metrics.json')} for i in [16,32,64]]
    final=w/'round17/final';fm=bind(final/'validation/metrics.json');receipt=bind(final/'fresh_reproduction_receipt.json');assert receipt['status']=='completed' and receipt['passed'] and receipt['test_generation_invocations']==1 and fm['correct']==291
    rows=jsonl(final/'validation/predictions.jsonl');evidence[(final/'validation/predictions.jsonl').relative_to(a.workspace).as_posix()]={'sha256':sha(final/'validation/predictions.jsonl'),'bytes':(final/'validation/predictions.jsonl').stat().st_size}
    sr=jsonl(sftbase/'validation-56/predictions.jsonl');assert rows==sr
    examples=[x for x in rows if x['id'] in ['validation_0003','validation_0156','validation_0065','validation_0095']]
    diag=bind(w/'round13/privileged_signal_diagnostic.json')
    out={'schema':1,'status':'completed','evidence_sha256':evidence,'baselines':baselines,'arms':arms,'rollouts':allroll,'sft':{'training_seconds':sft['training_seconds'],'total_updates':sft['total_updates'],'full_completion_tokens':sft['full_completion_tokens'],'validation':sftvals},'historical_grpo':{'training_seconds':old['training_seconds'],'validation':oldvals},'final':{'metrics':fm,'receipt':receipt,'examples':examples,'remaining_error_ids':[x['id'] for x in rows if not x['correct']],'sft56_native_identical':True},'signal_diagnostic':{k:diag[k] for k in ['native_completions','boundary_status_counts','groups','limitations']},'gpu':sft['gpu'],'software':{**old['software'],'python':old['python']},'totals':{'new_optimizer_updates':sum(x['totals']['optimizer_steps'] for x in arms),'new_generated_completions':sum(x['totals']['generated_completions'] for x in arms),'new_generated_tokens':sum(x['totals']['generated_completion_tokens'] for x in arms),'new_training_seconds':sum(x['training_seconds'] for x in arms),'full_checkpoint_evaluations':21,'diagnostic_component_backward_passes':sum(x['diagnostic_component_backward_passes'] for x in arms)},'failed_attempt':{'optimizer_updates':0,'generated_completions':128,'generated_tokens':3297,'seconds':24.660672700003488},'references':[{'id':1,'authors':'Hu, E. J. et al.','title':'LoRA: Low-Rank Adaptation of Large Language Models','year':2021,'url':'https://arxiv.org/abs/2106.09685'},{'id':2,'authors':'Shao, Z. et al.','title':'DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models','year':2024,'url':'https://arxiv.org/abs/2402.03300'},{'id':3,'authors':'Zhao, S. et al.','title':'Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models','year':2026,'url':'https://arxiv.org/abs/2601.18734v4'},{'id':4,'authors':'Mukherjee, S. et al.','title':'Do We Need Adam? Surprisingly Strong and Sparse Reinforcement Learning with SGD in LLMs','year':2026,'url':'https://arxiv.org/abs/2602.07729v2'}]}
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'report_evidence.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    with (a.output/'reward_source_data.csv').open('w',newline='',encoding='utf-8') as f:
        z=csv.DictWriter(f,fieldnames=list(allroll[0]));z.writeheader();z.writerows(allroll)
    print(json.dumps({'arms':len(arms),'rollout_records':len(allroll),'updates':out['totals']['new_optimizer_updates'],'report_evidence_sha256':sha(a.output/'report_evidence.json')}))
if __name__=='__main__':main()
