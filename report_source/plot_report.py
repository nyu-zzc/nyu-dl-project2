"""Python-only figure generation; see figure_contract.json for all decisions."""
import argparse, hashlib, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    e=json.loads(a.evidence.read_text());a.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.linewidth':.6})
    palette=['#0072B2','#56B4E9','#7A687B','#D55E00','#CC79A7','#666666','#009E73']
    styles=['-','--',':','-.','--',':','-']
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.55),gridspec_kw={'width_ratios':[1.2,1]})
    handles=[]
    for arm,color,style in zip(e['arms'],palette,styles):
        rows=[r for r in e['rollouts'] if r['arm']==arm['id']];assert len(rows)==64
        means=np.array([x['mean_reward'] for x in rows]).reshape(16,4).mean(1)
        h,=axs[0].plot(np.arange(2.5,65,4),means,color=color,ls=style,lw=1.25,label=arm['label']);handles.append(h)
        axs[1].plot([v['step'] for v in arm['validation']],[v['correct'] for v in arm['validation']],color=color,ls=style,lw=1.25,marker='o',ms=3)
    axs[0].set(xlabel='GRPO optimizer update',ylabel='Training reward (4-update mean)',xlim=(0,65),ylim=(.65,1.01))
    axs[1].axhline(291,color='#222222',lw=.8,ls='--');axs[1].text(63,291.15,'SFT: 291',ha='right',fontsize=7)
    axs[1].set(xlabel='GRPO optimizer update',ylabel='Validation correct / 300',xlim=(12,68),ylim=(286,292),xticks=[16,32,64],yticks=list(range(286,293)))
    for i,ax in enumerate(axs):
        ax.grid(axis='y',alpha=.18,lw=.5);ax.text(-.13,1.07,chr(97+i),transform=ax.transAxes,fontweight='bold',fontsize=10)
    fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,fontsize=6.8,bbox_to_anchor=(.5,.005))
    fig.subplots_adjust(left=.085,right=.985,bottom=.31,top=.90,wspace=.35)
    fig.savefig(a.output/'reward_curves.png',dpi=600,facecolor='white')
    fig.savefig(a.output/'reward_curves.pdf',facecolor='white')
    fig.savefig(a.output/'reward_curves.svg',facecolor='white')
    plt.close(fig)
    qa={'status':'generated_pending_visual_review','backend':'python/matplotlib','source_sha256':hashlib.sha256(a.evidence.read_bytes()).hexdigest(),'source_records':448,'arms':7,'validation_points':21,'aggregation':'non-overlapping groups of four raw rollout rewards','exclusions':0,'single_seed_per_arm':True,'no_confidence_intervals':True,'outputs':{str(x.name):hashlib.sha256(x.read_bytes()).hexdigest() for x in a.output.glob('reward_curves.*')}}
    (a.output/'figure_qa.json').write_text(json.dumps(qa,indent=2)+'\n')
if __name__=='__main__':main()
