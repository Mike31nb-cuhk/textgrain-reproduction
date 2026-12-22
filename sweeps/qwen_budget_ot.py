"""User-authorized coarse-first, then full KL-constrained OT sweep."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/matplotlib-watermark')
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import csv
import fcntl
import time
import numpy as np
from experiments_qwen.io import load,save,rows,digest
from experiments_qwen.run import initialize,sample
from experiments_qwen.algorithms import kl
from budgeted_ot import BudgetAlgorithms

BASE=ROOT/'output/qwen35_main_v3'
OUT=ROOT/'output/qwen35_budget_ot'
COARSE=[.2,.4,.6,.8,1.]
FINE=[.01,.025,.05,.1,.3,.5,.65,.7,.85,.9]
BETAS=COARSE+FINE

def status(stage,state='running',**kw):
    save(OUT/'pipeline_status.json',dict(stage=stage,state=state,pid=os.getpid(),updated=time.time(),**kw))

def report(records):
    cuts=load(BASE/'calibration_frozen.json')['values']
    table=[]
    for beta in BETAS:
        rs=[r for r in records if r['condition']['value']==beta]
        if not rs:continue
        ds=[d for r in rs for d in r['diagnostics'] if 'achieved_beta' in d]
        for domain in ('all','longform','finance'):
            rr=[r for r in rs if domain=='all' or r['domain']==domain]
            if not rr:continue
            for length in ('0','64'):
                hits=sum(r['detection'][length]['textgrain']['score']>cuts[length]['textgrain'] for r in rr)
                table.append(dict(condition=f'budget_ot_{beta:g}',kind='budget_ot',beta=beta,domain=domain,length=length,
                    n=len(rr),hits=hits,tpr=hits/len(rr),complete=len(rs)==100,
                    mean_token_kl=float(np.mean([np.mean([d['token_kl'] for d in r['diagnostics']]) for r in rr])),
                    generation_ms_per_token=float(np.mean([1000*r['seconds']/len(r['tokens']) for r in rr])),
                    watermark_transform_ms_per_token=float(np.mean([1000*np.mean([d['transform_seconds'] for d in r['diagnostics']]) for r in rr])),
                    max_dual_gap=max([d['dual_gap'] for d in ds],default=0),
                    budget_positions=len(ds),over_budget=sum(d['mean_column_kl']>beta*d['token_entropy']+1e-9 for d in ds),
                    lp_feasible_positions=sum(d['solver_status']=='LP feasible' for d in ds)))
    save(OUT/'summary_with_timing.json',table)
    if table:
        with (OUT/'summary_with_timing.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
    save(OUT/'progress.json',dict(responses=len(records),expected_responses=1500,
        primary_scores=2*len(records),expected_primary_scores=3000,
        complete_conditions=sum(r['complete'] for r in table if r['domain']=='all' and r['length']=='0')))
    main=[r for r in table if r['domain']=='all' and r['length']=='0']
    lines=['KL-constrained OT: live results (partial n is explicit)',
           'beta | n/100 | KL nats/token | detected | gen ms/token | transform ms/token | over-budget',
           *[f"{r['beta']:g} | {r['n']}/100 | {r['mean_token_kl']:.6f} | {r['hits']}/{r['n']} | {r['generation_ms_per_token']:.2f} | {r['watermark_transform_ms_per_token']:.2f} | {r['over_budget']}" for r in main]]
    (OUT/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    return main

def plot(main):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    prior=load(ROOT/'output/qwen35_beta_03/summary_with_timing.json')
    prior=[r for r in prior if r['domain']=='all' and r['length']=='0']
    old=sorted([r for r in prior if r['kind']=='textgrain' and r['beta'] not in (.65,.85)],key=lambda r:r['beta'])
    new=sorted([r for r in main if r['complete'] and r['beta'] not in (.65,.85)],key=lambda r:r['beta'])
    ref=next(r for r in prior if r['condition']=='unregularized')
    control=next(r for r in prior if r['condition']=='control')
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    with plt.rc_context({'font.size':11,'svg.fonttype':'none','pdf.fonttype':42}):
        fig,ax=plt.subplots(figsize=(11,6.3))
        for data,color,marker,label in [(old,'tab:blue','o','TextGrain (existing A.1 solver)'),(new,'tab:orange','s','KL-constrained OT (certified dual solver)')]:
            ax.plot([r['mean_token_kl'] for r in data],[r['tpr'] for r in data],color=color,marker=marker,ms=4,lw=1.2,label=label)
            high=[r for r in data if r['beta']>=.4]
            for r in data:
                x,y=r['mean_token_kl'],r['tpr']
                if r['beta']<.4:
                    xytext=(x+(.012 if color=='tab:blue' else -.005),y+(.055 if color=='tab:blue' else -.065))
                else:
                    i=high.index(r)
                    xytext=((.77 if color=='tab:blue' else 1.),1.01-.075*i)
                ax.annotate(f"β={r['beta']:g}",(x,y),xytext=xytext,ha='center',va='center',fontsize=8.5,color=color,
                            arrowprops=dict(arrowstyle='-',color=color,lw=.5,shrinkA=3,shrinkB=4))
        ax.scatter([ref['mean_token_kl']],[ref['tpr']],marker='D',s=38,color='tab:red',zorder=5,label='OT without KL budget')
        ax.annotate('No budget',(ref['mean_token_kl'],ref['tpr']),xytext=(.59,1.09),ha='center',fontsize=9,color='tab:red',arrowprops=dict(arrowstyle='-',color='tab:red',lw=.7))
        ax.scatter([0],[control['tpr']],marker='x',color='0.45',s=25,label='Unwatermarked control (FPR)')
        ax.set(xlabel='Mean token KL divergence (nats/token)',ylabel='Detection rate',title='Qwen3.5-9B: KL budget sweep',xlim=(-.02,1.08),ylim=(-.08,1.14))
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.set_yticks(np.arange(0,1.01,.2))
        ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,loc='lower right',fontsize=9)
        fig.tight_layout(rect=(0,.07,1,1))
        fig.text(.5,.035,f'Full-text detection · 100 prompts per plotted point · New sweep: {len(main)}/15 started, {sum(r["complete"] for r in main)}/15 complete',ha='center',fontsize=9)
        for ext in ('png','svg','pdf'):fig.savefig(dest/f'kl_detection_budget_comparison.{ext}',dpi=220,facecolor='white')
        plt.close(fig)
    save(dest/'plot_data.json',dict(textgrain=old,budget_ot=new,no_budget=ref,control=control,hidden_betas=[.65,.85]))

def validate_condition(model,alg,c,records):
    rs=[r for r in records if r['condition']['id']==c['id']]
    ids={r['id'] for r in load(OUT/'splits.json') if r['split']=='test'}
    assert len(rs)==100 and {r['id'] for r in rs}==ids
    for r in rs:
        assert len(r['tokens'])==len(r['diagnostics'])==128
        for d in r['diagnostics']:
            if 'achieved_beta' in d:
                assert d['mean_column_kl']<=c['value']*d['token_entropy']+1e-9
                assert d['row_error']<1e-8 and d['column_error']<1e-8 and d['dual_gap']<=1e-5
    r=rs[0];encoded=model.tokenizer.encode(r['text'],add_special_tokens=False)
    assert encoded==r['retokenized']
    for n in ('0','64'):
        assert alg.score(encoded[:int(n)] if int(n) else encoded,'textgrain')==r['detection'][n]['textgrain']
    hist=r['prompt_tokens'].copy();past=None;seen=set();errors=[]
    for t,token in enumerate(r['tokens']):
        p,past=model.probabilities(hist if past is None else [r['tokens'][t-1]],past)
        context=tuple(hist[-alg.wm.context_width:]);q,_=alg.transform(p,hist,dict(kind='control') if context in seen else c)
        errors.append(abs(kl(q,p)-r['diagnostics'][t]['token_kl']));seen.add(context);hist.append(token)
    assert max(errors)<1e-4
    audit=load(OUT/'audit.json') if (OUT/'audit.json').exists() else {}
    audit[c['id']]=dict(passed=True,n=100,kl_replay_positions=128,max_kl_replay_error=max(errors))
    save(OUT/'audit.json',audit)

def main():
    OUT.mkdir(exist_ok=True)
    if len(sys.argv)>1 and sys.argv[1]=='report':plot(report(rows(OUT/'test.jsonl')));return
    with (OUT/'pipeline.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=load(BASE/'config.json');cfg['betas']=BETAS
        initialize(cfg,OUT)
        for name,value in load(BASE/'code_manifest.json').items():assert digest(ROOT/name)==value
        sources={p:digest(ROOT/p) for p in ['sweeps/budgeted_ot.py','sweeps/qwen_budget_ot.py']}
        if (OUT/'extension_source.json').exists():assert load(OUT/'extension_source.json')==sources
        save(OUT/'extension_source.json',sources)
        for name in ('splits.json','calibration_frozen.json'):save(OUT/name,load(BASE/name))
        save(OUT/'thresholds.json',load(BASE/'calibration_frozen.json'))
        panel=[dict(id=f'budget_ot_{b:g}',kind='budget_ot',family='textgrain',value=b) for b in BETAS]
        save(OUT/'conditions.json',panel)
        save(OUT/'provenance.json',dict(parent=str(BASE),coarse=COARSE,fine=FINE,expected_responses=1500,expected_primary_scores=3000,
            budget='mean column KL <= beta * original token entropy',primal='maximize reward with fixed marginals; no extra regularizer',
            solver='Convex Lagrange dual (L-BFGS-B); feasible LP endpoint; marginal correction and explicit primal-dual gap <= 1e-5',
            beta_zero='reuse original control',same_prompts_key_sampling_seeds_thresholds=True,
            hidden_betas_in_plot=[.65,.85],parent_hashes={n:digest(BASE/n) for n in ('config.json','splits.json','calibration_frozen.json','test.jsonl')},
            timing='Instrumented sequential runs; generation includes model/prefill/full KL/sampling, excludes detector and loading. Transform measured separately.'))
        records=rows(OUT/'test.jsonl');plot(report(records))
        status('loading')
        from experiments_qwen.model import Model
        model=Model(cfg,load(BASE/'environment.json')['model']);alg=BudgetAlgorithms(cfg,model.vocab)
        assert model.manifest['blocked_token_ids']==load(BASE/'environment.json')['blocked_token_ids']
        save(OUT/'environment.json',model.manifest)
        data=[r for r in load(OUT/'splits.json') if r['split']=='test']
        prior_audit=load(OUT/'audit.json') if (OUT/'audit.json').exists() else {}
        done={(r['id'],r['condition']['id']) for r in records}
        for i,c in enumerate(panel):
            if c['id'] in prior_audit and all((r['id'],c['id']) in done for r in data):
                print('REUSE AUDITED',c['id'],flush=True)
                continue
            status('generate',condition=c['id'],phase='coarse' if i<5 else 'fine')
            for rec in data:
                if (rec['id'],c['id']) in done:continue
                r=sample(cfg,model,alg,OUT,rec,c,'test')
                if r is not None:records.append(r);done.add((rec['id'],c['id']));report(records)
            status('verify',condition=c['id']);validate_condition(model,alg,c,records)
            plot(report(records))
            print('COMPLETE',c['id'],flush=True)
        assert len(records)==1500
        for name,value in sources.items():assert digest(ROOT/name)==value
        for name,value in load(BASE/'code_manifest.json').items():assert digest(ROOT/name)==value
        save(OUT/'completion_audit.json',dict(complete=True,responses=1500,primary_scores=3000,conditions=15))
        save(OUT/'finalize_status.json',dict(phase='complete'));status('all','finished')

if __name__=='__main__':
    try:main()
    except Exception as e:
        OUT.mkdir(exist_ok=True);status('failed','failed',error=repr(e));raise
