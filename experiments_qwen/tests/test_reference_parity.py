"""Numerical parity with archived upstream source, including seeded code."""
import ast
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import pytest
from experiments_qwen.algorithms import Algorithms

VENDOR=Path(__file__).resolve().parents[1]/'vendor'

def source(filename):
    # The MCMark repository has no license, so its files are not redistributed here.
    # vendor/SOURCES.json lists their URLs and hashes; tests that need them are skipped.
    path=VENDOR/filename
    if not path.exists():pytest.skip(f'{filename} is not in vendor/ (see vendor/SOURCES.json)')
    return path.read_text()

def upstream_classes(filename,names):
    tree=ast.parse(source(filename))
    nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names]
    for node in nodes:node.bases=[]
    env=dict(torch=torch,LongTensor=torch.LongTensor,FloatTensor=torch.FloatTensor,
             BoolTensor=torch.BoolTensor,Union=__import__('typing').Union,
             AbstractWatermarkCode=object,AbstractReweight=object,KGWConfig=object,
             sqrt=__import__('math').sqrt,time=__import__('time'))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),filename,'exec'),env)
    return env

@pytest.mark.parametrize('vocab',[32,35])
def test_mcmark_matches_author_code(vocab):
    env=upstream_classes('mcmark.py',['MCMark_WatermarkCode','MC_Reweight'])
    alg=Algorithms(dict(key='test',blocks=4,columns=4,context_width=4),vocab)
    history=[1,5,4,3]
    import hashlib
    ctx=np.array(history,dtype=np.int64).tobytes()
    seed=int.from_bytes(hashlib.sha256(b'test'+ctx).digest(),'big')%(2**32-1)
    code=env['MCMark_WatermarkCode'].from_random([torch.Generator().manual_seed(seed)],vocab,4)
    p=np.random.default_rng(7).dirichlet(np.ones(vocab));p[-1]=0;p/=p.sum()
    with np.errstate(divide='ignore'):logits=torch.tensor(np.log(p))[None,:]
    reference=torch.softmax(env['MC_Reweight'](4).reweight_logits(code,logits),dim=-1)[0].numpy()
    q,_=alg.transform(p,history,dict(kind='mcmark'))
    np.testing.assert_allclose(q,reference,atol=1e-12)

def test_kgw_prf_and_greenlist_match_markllm():
    env=upstream_classes('kgw.py',['KGWUtils'])
    cfg=SimpleNamespace(device='cpu',hash_key=15485863,vocab_size=35,prefix_length=1,
                        f_scheme='time',window_scheme='left',gamma=.5)
    ref=env['KGWUtils'](cfg)
    alg=Algorithms(dict(key='test',blocks=4,columns=4,context_width=4),35)
    for history in ([1,2],[7,5],[0,34]):
        ids=ref.get_greenlist_ids(torch.tensor(history)).numpy()
        np.testing.assert_array_equal(np.flatnonzero(alg.kgw_green(history)),np.sort(ids))


def test_mcmark_binomial_tail_matches_author_evaluation():
    import math
    tree=ast.parse(source('mcmark_evaluation.py'))
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_split_fpr')
    env=dict(math=math)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'mcmark_evaluation.py','exec'),env)
    alg=Algorithms(dict(key='test',blocks=4,columns=4,context_width=4),35)
    d=alg.score(list(range(30)),'mcmark')
    p=env['get_split_fpr'](d['n_scored'],d['hits'],4)
    assert d['p_value']==pytest.approx(p)
    assert d['score']==pytest.approx(-math.log(p))
