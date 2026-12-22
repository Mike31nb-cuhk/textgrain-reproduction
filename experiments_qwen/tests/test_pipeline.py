"""Small synthetic plumbing test; its outputs are never scientific results."""
import copy
from pathlib import Path
import numpy as np
from experiments_qwen.io import load,save,ROOT,rows
from experiments_qwen.algorithms import Algorithms
from experiments_qwen.run import develop,generate,sample
from experiments_qwen.report import report

class Tokenizer:
    chat_template='synthetic'
    def encode(self,text,add_special_tokens=False):return [ord(c)%8 for c in text]

class FakeModel:
    def __init__(self,cfg):self.cfg=cfg
    def generate(self,prompt,algorithm,condition,rng,bank_stride=None):
        from experiments_qwen.algorithms import kl
        history=[1,2,3,4];output=[];ds=[];bank=[]
        for t in range(self.cfg['tokens']):
            p=np.arange(1,9,dtype=float);p/=p.sum()
            q,d=algorithm.transform(p,history,condition)
            w=int(rng.choice(8,p=q));output.append(w)
            if bank_stride and t%bank_stride==0:bank.append((p,history[-4:].copy()))
            ds.append(dict(token_kl=kl(q,p),transform_seconds=.001,**d));history.append(w)
        return dict(text='answer '+str(output),tokens=output,retokenized=output,
                    prompt_tokens=[1,2,3,4],diagnostics=ds,seconds=.1),bank

def test_full_pipeline_with_synthetic_model(tmp_path,monkeypatch):
    import transformers
    import experiments_qwen.report as report_module
    import experiments_qwen.run as run_module
    cfg=load(ROOT/'experiments_qwen/config/main.json')
    cfg.update(tokens=6,blocks=2,columns=2,context_width=4,bootstrap=10,bank_stride=3,diversity_prompts=1,diversity_repeats=2)
    data=[dict(id=f'{d}_{s}',domain=d,split=s,prompt='question',references=['answer'])
          for d in ('longform','finance') for s in ('development','calibration','test')]
    alg=Algorithms(cfg,8);model=FakeModel(cfg)
    save(tmp_path/'environment.json',dict(vocab=8,model=dict(path='synthetic')))
    develop(cfg,model,alg,tmp_path,data)
    assert len(load(tmp_path/'conditions.json'))==16
    generate(cfg,model,alg,tmp_path,data)
    assert len(rows(tmp_path/'test.jsonl'))==32
    assert len(rows(tmp_path/'diversity.jsonl'))==12
    # Exact resume should not duplicate records or resample.
    generate(cfg,model,alg,tmp_path,data)
    assert len(rows(tmp_path/'test.jsonl'))==32
    monkeypatch.setattr(transformers.AutoTokenizer,'from_pretrained',lambda *a,**k:Tokenizer())
    report(cfg,tmp_path,data)
    assert load(tmp_path/'completion_audit.json')['complete']
    assert all((tmp_path/f).exists() for f in ('summary.csv','beta_mean_kl.png','beta_tpr.png','kl_tpr.png'))


def test_fixed_lambda_bracket_avoids_unnecessary_extreme_endpoint():
    from experiments_qwen.run import fixed_bracket
    calls=[]
    def evaluate(value):
        calls.append(value)
        if value<.5:raise RuntimeError('Numerically singular endpoint')
        return .4/value
    lo,hi=fixed_bracket(evaluate,.1)
    assert evaluate(lo)>=.1>=evaluate(hi)
    assert min(calls)>=1
    lo,hi=fixed_bracket(lambda value:.1/value,.15)
    assert .1/lo>=.15>=.1/hi
