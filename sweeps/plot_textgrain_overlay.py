"""Read-only combined KL/detection figures from completed experiments."""
import os,json,csv
os.environ.setdefault('MPLCONFIGDIR','/tmp/matplotlib-watermark')
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/qwen35_comparison';OUT.mkdir(exist_ok=True)
load=lambda p:json.loads(p.read_text())
def main_rows(name):
    return [r for r in load(ROOT/'output'/name/'summary_with_timing.json') if r['domain']=='all' and str(r['length'])=='0']
old_all=main_rows('qwen35_beta_03')
old=sorted([r for r in old_all if r['kind']=='textgrain'],key=lambda r:r['beta'])
new=sorted(main_rows('qwen35_budget_ot'),key=lambda r:r['beta'])
uniform=sorted(main_rows('qwen35_reward_ablation'),key=lambda r:r['beta'])
columns=sorted(main_rows('qwen35_column_ablation'),key=lambda r:r['columns'])
for name in ('qwen35_budget_ot','qwen35_reward_ablation','qwen35_column_ablation'):
    assert load(ROOT/'output'/name/'final_independent_audit.json')['passed']
assert len(new)==15 and len(old)==15 and len(uniform)==6 and len(columns)==4
assert all(r['n']==100 for r in old+new+uniform+columns)
assert next(r for r in new if r['beta']==.2)['mean_token_kl']==columns[0]['mean_token_kl']
ref={r['condition']:r for r in old_all if r['kind']!='textgrain'}
kgw=sorted([r for r in old_all if r['kind']=='kgw'],key=lambda r:r['mean_token_kl'])
hidden={.65,.85}
shown=lambda rows:[r for r in rows if r['beta'] not in hidden]
C=dict(new='#008c95',old='#8a939b',uniform='#397f42',columns='#8650a0',other='#ed753e')
positions={.01:(.037,.065),.025:(.065,.19),.05:(.085,.31),.1:(.135,.65),.2:(.25,.83),
           .3:(.29,1.015),.4:(.415,1.035),.5:(.48,1.10),.6:(.56,1.10),
           .7:(.60,1.025),.8:(.74,.99),.9:(.74,.93),1.:(.80,.86)}

def line(ax,rows,color,marker,label,*,ls='-',hollow=False,lw=1.5,z=3):
    ax.plot([r['mean_token_kl'] for r in rows],[r['tpr'] for r in rows],marker=marker,ls=ls,color=color,
            markerfacecolor='white' if hollow else color,markeredgecolor=color,ms=5,lw=lw,label=label,zorder=z)

def note(ax,xy,text,where,color='0.2',size=9):
    ax.annotate(text,xy,xytext=where,ha='center',va='center',fontsize=size,color=color,
                arrowprops=dict(arrowstyle='-',color=color,lw=.65,shrinkA=3,shrinkB=4),zorder=12,
                bbox=dict(facecolor='white',edgecolor='none',pad=.6,alpha=.9))

def draw(complete=False):
    with plt.rc_context({'font.size':11,'svg.fonttype':'none'}):
        fig=plt.figure(figsize=(11.5,7.4))
        ax=fig.add_axes((.085,.29,.88,.61) if complete else (.085,.25,.88,.65))
        if complete:line(ax,shown(old),C['old'],'o','TextGrain: original A.1 solver',hollow=True,lw=1,z=2)
        line(ax,[ref['control']]+shown(new),C['new'],'o','TextGrain: beta sweep (M=16, Gumbel)',z=5)
        if complete:
            line(ax,uniform,C['uniform'],'^','TextGrain: Uniform-reward ablation',ls='--',lw=1.2,z=4)
            upos={.1:(.092,.47),.2:(.19,.70),.4:(.365,.81),.6:(.52,.86),.8:(.59,.75),1.:(.71,.69)}
            for r in uniform:note(ax,(r['mean_token_kl'],r['tpr']),f"β={r['beta']:g}",upos[r['beta']],C['uniform'],8.5)
        ax.scatter([r['mean_token_kl'] for r in columns[1:]],[r['tpr'] for r in columns[1:]],marker='D',s=42,
                   facecolors='white',edgecolors=C['columns'],linewidths=1.8,zorder=8,label='TextGrain: M=32/64/128 (beta=0.2)')
        line(ax,kgw,C['other'],'s','Other watermarks',hollow=True,lw=1.25,z=6)
        for name in ('mcmark','gumbel'):
            r=ref[name];ax.scatter([r['mean_token_kl']],[r['tpr']],marker='s',s=72,facecolors='none',edgecolors=C['other'],linewidths=1.9,zorder=7)
        r=ref['unregularized'];end=next(x for x in new if x['beta']==1)
        assert r['mean_token_kl']==end['mean_token_kl'] and r['tpr']==end['tpr']
        ax.scatter([r['mean_token_kl']],[r['tpr']],s=100,facecolors='none',edgecolors=C['new'],linewidths=1.4,zorder=6)
        for r in shown(new):
            label=f"β={r['beta']:g}" if r['beta']!=1 else 'β=1 / no budget'
            note(ax,(r['mean_token_kl'],r['tpr']),label,positions[r['beta']],C['new'])
        note(ax,(kgw[-1]['mean_token_kl'],kgw[-1]['tpr']),'KGW',(.13,1.07),C['other'],11)
        note(ax,(ref['mcmark']['mean_token_kl'],ref['mcmark']['tpr']),'MCMark',(.34,1.135),C['other'],11)
        note(ax,(ref['gumbel']['mean_token_kl'],ref['gumbel']['tpr']),'Gumbel-max',(.90,1.10),C['other'],11)
        ax.set(xlabel='Distortion: mean token KL (nats/token)',ylabel='Detection rate (%)',xlim=(-.02,1.03),ylim=(-.025,1.18),yticks=[0,.25,.5,.75,1])
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.spines[['top','right']].set_visible(False)
        ax.yaxis.grid(color='.9',lw=.7,zorder=0);ax.set_axisbelow(True)
        ax.set_title('Qwen3.5-9B: TextGrain variants and watermark baselines' if complete else 'Qwen3.5-9B: TextGrain beta sweep + column-count ablation',fontsize=14,pad=18)

        zoom=ax.inset_axes([.53,.08,.43,.43]);zoom.set_facecolor('white')
        zoom.scatter([columns[0]['mean_token_kl']],[columns[0]['tpr']],c=C['new'],s=30,zorder=5)
        zoom.scatter([r['mean_token_kl'] for r in columns[1:]],[r['tpr'] for r in columns[1:]],facecolors='white',edgecolors=C['columns'],marker='D',linewidths=1.6,s=38,zorder=5)
        zoom.scatter([kgw[-1]['mean_token_kl']],[kgw[-1]['tpr']],facecolors='white',edgecolors=C['other'],marker='s',linewidths=1.6,s=45,zorder=5)
        places={16:(.194,.826),32:(.180,.845),64:(.203,.895),128:(.182,.979)}
        for r in columns:note(zoom,(r['mean_token_kl'],r['tpr']),f"M={r['columns']}",places[r['columns']],C['new'] if r['columns']==16 else C['columns'],9)
        note(zoom,(kgw[-1]['mean_token_kl'],kgw[-1]['tpr']),'KGW',(.215,.925),C['other'],9)
        zoom.set(xlim=(.175,.222),ylim=(.80,1.01),xticks=[.18,.20,.22],yticks=[.8,.9,1])
        zoom.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));zoom.tick_params(labelsize=8)
        zoom.spines[['top','right']].set_visible(False);zoom.spines[['left','bottom']].set_color('.6')
        zoom.set_title('Zoom: column sweep at beta=0.2',fontsize=10,pad=6)
        handles,labels=ax.get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.52,.105),ncol=2,frameon=False,fontsize=9.5,columnspacing=2)
        fig.text(.52,.077,'Full-text detection; 100 prompts per point. Frozen calibration thresholds; actual test FPR differs between methods / M.',ha='center',fontsize=8.8)
        fig.text(.52,.047,'B=16. New solver used unless labeled A.1. M=16 at beta=0.2 is reused; beta=1 coincides with no-budget OT.',ha='center',fontsize=8.6,color='.35')
        fig.text(.52,.018,'Beta 0.65 / 0.85 hidden as requested. No confidence regions. The point at KL=0 is the unwatermarked-control FPR.',ha='center',fontsize=8.6,color='.35')
        stem='textgrain_all_variants' if complete else 'textgrain_beta_and_columns'
        for ext in ('png','svg'):fig.savefig(OUT/f'{stem}.{ext}',dpi=240,facecolor='white')
        plt.close(fig)

table=[]
for series,data,default_m in [('A.1 beta sweep',old,16),('Certified beta sweep',new,16),('Uniform reward',uniform,16),('Column sweep',columns[1:],None),('Baseline',[ref['control']]+kgw+[ref[x] for x in ('mcmark','gumbel','unregularized')],None)]:
    for r in data:
        table.append(dict(series=series,condition=r['condition'],beta=r.get('beta'),columns=r.get('columns',default_m),
            n=r['n'],mean_token_kl=r['mean_token_kl'],detection_rate=r['tpr'],generated_fpr=r.get('generated_fpr'),reference_fpr=r.get('reference_fpr'),
            shown_main=series not in ('A.1 beta sweep','Uniform reward') and r.get('beta') not in hidden,
            shown_all=r.get('beta') not in hidden))
with (OUT/'plot_data.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
(OUT/'plot_data.json').write_text(json.dumps(dict(records=table,scope='Existing per-method calibrated full-text results; not equal test FPR. Columns M=16 reuses certified beta=.2. No-budget and certified beta=1 are identical outputs.',hidden_betas=sorted(hidden)),indent=2))
draw(False);draw(True)
(OUT/'README.txt').write_text('Combined figures; no experiments rerun.\n'
    'textgrain_beta_and_columns.png/.svg: certified TextGrain beta sweep, M=32/64/128 at beta=.2, KGW/MCMark/Gumbel-max.\n'
    'textgrain_all_variants.png/.svg: additionally overlays the original A.1 solver and Uniform-reward ablation.\n'
    'All points retain exact measured coordinates. Insets show the same column points, not additional samples.\n'
    'Full-text detection, n=100 per condition. Theoretical p<.01 results are NOT mixed into these calibrated results.\n'
    'M=16 is already on the certified curve; beta=1 overlaps the no-budget point. Neither is an independent replicated experiment.\n'
    'Each M has its own frozen calibration threshold. Full-text generated-test FPR for M=16/32/64/128 is 2/2/0/3%.\n'
    'Original A.1 includes previously documented numerical budget exceptions; see its audit records.\n'
    'Beta .65/.85 omitted from display only. Full table and display flags: plot_data.csv/json.\n'
    'Rebuild: .venv/bin/python sweeps/plot_textgrain_overlay.py\n')
print(OUT)
