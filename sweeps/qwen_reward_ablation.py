"""Same certified KL-constrained solver; Gumbel versus Uniform rewards."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/matplotlib-watermark')
import sys,csv,fcntl,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from experiments_qwen.io import load,save,rows,digest
from experiments_qwen.run import initialize,sample
from uniform_reward_ot import UniformRewardAlgorithms
import qwen_budget_ot as common

BASE=ROOT/'output/qwen35_main_v3'
GUMBEL=ROOT/'output/qwen35_budget_ot'
OUT=ROOT/'output/qwen35_reward_ablation'
BETAS=[.1,.2,.4,.6,.8,1.]
common.OUT=OUT

def status(stage,state='running',**kw):
    save(OUT/'pipeline_status.json',dict(stage=stage,state=state,pid=os.getpid(),updated=time.time(),**kw))

def report(records):
    cuts=load(BASE/'calibration_frozen.json')['values'];table=[]
    for beta in BETAS:
        rs=[r for r in records if r['condition']['value']==beta]
        for domain in ('all','longform','finance'):
            rr=[r for r in rs if domain=='all' or r['domain']==domain]
            if not rr:continue
            ds=[d for r in rr for d in r['diagnostics'] if 'achieved_beta' in d]
            for length in ('0','64'):
                hits=sum(r['detection'][length]['textgrain']['score']>cuts[length]['textgrain'] for r in rr)
                table.append(dict(condition=f'uniform_reward_{beta:g}',kind='uniform_reward',beta=beta,domain=domain,length=length,
                    n=len(rr),hits=hits,tpr=hits/len(rr),complete=len(rs)==100,
                    mean_token_kl=float(np.mean([np.mean([d['token_kl'] for d in r['diagnostics']]) for r in rr])),
                    generation_ms_per_token=float(np.mean([1000*r['seconds']/len(r['tokens']) for r in rr])),
                    watermark_transform_ms_per_token=float(np.mean([1000*np.mean([d['transform_seconds'] for d in r['diagnostics']]) for r in rr])),
                    mean_column_kl=float(np.mean([d['mean_column_kl'] for d in ds])),
                    budget_utilization=sum(d['mean_column_kl'] for d in ds)/sum(beta*d['token_entropy'] for d in ds),
                    max_dual_gap=max(d['dual_gap'] for d in ds),budget_positions=len(ds),
                    over_budget=sum(d['mean_column_kl']>beta*d['token_entropy']+1e-9 for d in ds)))
    save(OUT/'summary_with_timing.json',table)
    if table:
        with (OUT/'summary_with_timing.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
    main=[r for r in table if r['domain']=='all' and r['length']=='0']
    save(OUT/'progress.json',dict(responses=len(records),expected_responses=600,primary_scores=2*len(records),expected_primary_scores=1200,
         complete_conditions=sum(r['complete'] for r in main)))
    lines=['Reward ablation: live results; only complete n=100 points are plotted.',
        'beta | n/100 | token KL | detected | generation ms/token | transform ms/token | budget utilization',
        *[f"{r['beta']:g} | {r['n']}/100 | {r['mean_token_kl']:.6f} | {r['hits']}/{r['n']} | {r['generation_ms_per_token']:.2f} | {r['watermark_transform_ms_per_token']:.2f} | {r['budget_utilization']:.4f}" for r in main]]
    (OUT/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    return main

def plot(main):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    g=[r for r in load(GUMBEL/'summary_with_timing.json') if r['domain']=='all' and r['length']=='0' and r['beta'] in BETAS]
    audit=load(OUT/'audit.json') if (OUT/'audit.json').exists() else {}
    u=[r for r in main if r['complete'] and r['condition'] in audit]
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(8.8,5.3))
    for data,color,marker,label,sign in [(g,'tab:orange','s','Gumbel reward (existing results)',1),(u,'tab:green','o','Uniform reward (ablation)',-1)]:
        rr=sorted(data,key=lambda r:r['beta'])
        if not rr:continue
        ax.plot([r['mean_token_kl'] for r in rr],[r['tpr'] for r in rr],marker+'-',color=color,ms=4,lw=1.4,label=label)
        for r in rr:
            xy=(r['mean_token_kl'],r['tpr'])
            if r['beta']<.6:
                xytext=(xy[0],xy[1]+sign*.06)
            else:
                xytext=(.74,(.98 if sign>0 else .66)-[.6,.8,1.].index(r['beta'])*.065)
            ax.annotate(f"β={r['beta']:g}",xy,xytext=xytext,ha='center',va='center',fontsize=9,color=color,
                        arrowprops=dict(arrowstyle='-',color=color,lw=.55,shrinkA=3,shrinkB=4))
    ax.set(title='Qwen3.5-9B: reward-distribution ablation',xlabel='Mean token KL divergence (nats/token)',ylabel='Detection rate',xlim=(-.01,.82),ylim=(0,1.12))
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.set_yticks([0,.2,.4,.6,.8,1])
    ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,loc='lower right',fontsize=9)
    fig.tight_layout(rect=(0,.10,1,1))
    fig.text(.5,.055,f'Same KL-constrained solver and detector; 100 prompts per point. Uniform: {len(u)}/6 levels audited.',ha='center',fontsize=8.5)
    fig.text(.5,.02,'Same underlying uniform draws; only their transformation into rewards changes.',ha='center',fontsize=8.5,color='0.4')
    for ext in ('png','svg'):fig.savefig(dest/f'reward_ablation_kl_detection.{ext}',dpi=240,facecolor='white')
    plt.close(fig)
    save(dest/'plot_data.json',dict(gumbel=g,uniform=u))

def final_audit(records):
    baseline={}
    for r in rows(GUMBEL/'test.jsonl'):
        if r['condition']['value'] in BETAS:baseline[(r['id'],r['condition']['value'])]=r
    assert len(records)==600
    cuts=load(BASE/'calibration_frozen.json')['values'];paired=[]
    for beta in BETAS:
        rr=[r for r in records if r['condition']['value']==beta]
        assert len(rr)==100
        for r in rr:
            g=baseline[(r['id'],beta)];assert r['sampling_seed']==g['sampling_seed'] and r['prompt_tokens']==g['prompt_tokens']
        for length in ('0','64'):
            g_hits=[baseline[(r['id'],beta)]['detection'][length]['textgrain']['score']>cuts[length]['textgrain'] for r in rr]
            u_hits=[r['detection'][length]['textgrain']['score']>cuts[length]['textgrain'] for r in rr]
            gkl=[np.mean([d['token_kl'] for d in baseline[(r['id'],beta)]['diagnostics']]) for r in rr]
            ukl=[np.mean([d['token_kl'] for d in r['diagnostics']]) for r in rr]
            paired.append(dict(beta=beta,length=length,n=100,gumbel_kl=float(np.mean(gkl)),uniform_kl=float(np.mean(ukl)),
                gumbel_detected=sum(g_hits),uniform_detected=sum(u_hits),
                gumbel_only=sum(g and not u for g,u in zip(g_hits,u_hits)),uniform_only=sum(u and not g for g,u in zip(g_hits,u_hits)),
                gumbel_generation_ms_per_token=float(np.mean([1000*baseline[(r['id'],beta)]['seconds']/128 for r in rr])),
                uniform_generation_ms_per_token=float(np.mean([1000*r['seconds']/128 for r in rr])),
                gumbel_transform_ms_per_token=float(np.mean([1000*np.mean([d['transform_seconds'] for d in baseline[(r['id'],beta)]['diagnostics']]) for r in rr])),
                uniform_transform_ms_per_token=float(np.mean([1000*np.mean([d['transform_seconds'] for d in r['diagnostics']]) for r in rr]))))
    save(OUT/'paired_comparison.json',paired)
    with (OUT/'paired_comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=paired[0]);w.writeheader();w.writerows(paired)
    ds=[d for r in records for d in r['diagnostics'] if 'achieved_beta' in d]
    assert all(d['mean_column_kl']<=d['requested_beta']*d['token_entropy']+1e-9 for d in ds)
    audit=load(OUT/'audit.json');assert len(audit)==6 and all(a['passed'] for a in audit.values())
    save(OUT/'final_independent_audit.json',dict(passed=True,responses=600,primary_scores=1200,conditions=6,
        max_model_kl_replay_error=max(a['max_kl_replay_error'] for a in audit.values()),
        max_dual_gap=max(d['dual_gap'] for d in ds),over_budget_positions=0,
        common_detector='s=-log(1-U); original textgrain score and frozen thresholds; no test tuning',
        same_sampling_seed_and_prompt_tokens=True))

def main():
    OUT.mkdir(exist_ok=True)
    if len(sys.argv)>1 and sys.argv[1]=='report':plot(report(rows(OUT/'test.jsonl')));return
    with (OUT/'pipeline.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=load(BASE/'config.json');cfg['betas']=BETAS;initialize(cfg,OUT)
        sources={p:digest(ROOT/p) for p in ['sweeps/budgeted_ot.py','sweeps/qwen_budget_ot.py','sweeps/uniform_reward_ot.py','sweeps/qwen_reward_ablation.py']}
        if (OUT/'extension_source.json').exists():assert load(OUT/'extension_source.json')==sources
        save(OUT/'extension_source.json',sources)
        for p,h in load(BASE/'code_manifest.json').items():assert digest(ROOT/p)==h
        assert load(GUMBEL/'final_independent_audit.json')['passed']
        for name in ('splits.json','calibration_frozen.json'):save(OUT/name,load(BASE/name))
        save(OUT/'thresholds.json',load(BASE/'calibration_frozen.json'))
        panel=[dict(id=f'uniform_reward_{b:g}',kind='uniform_reward',family='textgrain',value=b) for b in BETAS]
        save(OUT/'conditions.json',panel)
        save(OUT/'provenance.json',dict(betas=BETAS,expected_responses=600,expected_primary_scores=1200,
            change='Gumbel standardized rewards -> sqrt(12)*(U-.5), same underlying keyed U table',
            held_fixed=['certified KL constrained solver','block partition','column PRF','key','prompts','sampling seeds','temperature','model checkpoint','detector','thresholds'],
            common_detector='Original score = -log(1-U); Exp(1) null for uniform U. Thresholds reused, no test recalibration.',
            scope='Component ablation under a fixed detector, not separately optimized complete algorithms; same beta need not yield identical actual-path KL.',
            baseline=str(GUMBEL),baseline_hashes={n:digest(GUMBEL/n) for n in ('test.jsonl','config.json','final_independent_audit.json','extension_source.json')},
            stopping_rule='All six beta levels and 100 fixed test prompts each, regardless of detection results.',
            timing='Sequential runs, no randomized load/warmup control. Generation includes instrumentation; transform separately timed.'))
        records=rows(OUT/'test.jsonl');plot(report(records));status('loading')
        from experiments_qwen.model import Model
        model=Model(cfg,load(BASE/'environment.json')['model']);alg=UniformRewardAlgorithms(cfg,model.vocab)
        assert model.manifest['blocked_token_ids']==load(BASE/'environment.json')['blocked_token_ids']
        save(OUT/'environment.json',model.manifest)
        data=[r for r in load(OUT/'splits.json') if r['split']=='test'];done={(r['id'],r['condition']['id']) for r in records}
        audit=load(OUT/'audit.json') if (OUT/'audit.json').exists() else {}
        for c in panel:
            if c['id'] in audit and all((r['id'],c['id']) in done for r in data):continue
            status('generate',condition=c['id'])
            for rec in data:
                if (rec['id'],c['id']) in done:continue
                r=sample(cfg,model,alg,OUT,rec,c,'test')
                if r is not None:records.append(r);done.add((rec['id'],c['id']));report(records)
            status('verify',condition=c['id']);common.validate_condition(model,alg,c,records)
            plot(report(records));print('COMPLETE',c['id'],flush=True)
        status('verify_all');final_audit(records)
        for p,h in sources.items():assert digest(ROOT/p)==h
        for p,h in load(BASE/'code_manifest.json').items():assert digest(ROOT/p)==h
        save(OUT/'completion_audit.json',dict(complete=True,responses=600,primary_scores=1200,conditions=6))
        save(OUT/'finalize_status.json',dict(phase='complete'));status('all','finished')

if __name__=='__main__':
    try:main()
    except Exception as e:
        OUT.mkdir(exist_ok=True);status('failed','failed',error=repr(e));raise
