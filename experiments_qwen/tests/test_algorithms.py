import numpy as np
import pytest
from experiments_qwen.algorithms import Algorithms,kl,unregularized,conditions
from experiments_qwen.report import threshold,auc,wilson

CFG=dict(key='test',blocks=2,columns=2,context_width=2,betas=[0,.05,.1,.2])

def test_transport_does_not_collapse_each_column():
    rho=np.array([.6,.4]);pi=unregularized(rho,np.array([[0.,1.],[1.,0.]]))
    np.testing.assert_allclose(pi,[[.5,.1],[0.,.4]],atol=1e-10)
    np.testing.assert_allclose(pi.sum(1),rho)
    np.testing.assert_allclose(pi.sum(0),[.5,.5])

@pytest.mark.parametrize('kind,value',[('textgrain',.1),('fixed',1.),('unregularized',0),('mixture',.5),('soft',1.),('kgw',2.),('mcmark',0),('gumbel',0),('control',0)])
def test_normalized_support_and_kl(kind,value):
    alg=Algorithms(CFG,5);p=np.array([.4,.2,.3,.1,0.])
    q,d=alg.transform(p,[1,2],dict(kind=kind,value=value))
    assert np.all(q>=0) and q.sum()==pytest.approx(1)
    assert q[-1]==0 and kl(q,p)>=-1e-12
    if kind=='control':np.testing.assert_array_equal(q,p)

def test_mcmark_average_unbiased_even_unbalanced_vocab():
    alg=Algorithms(CFG,5);p=np.array([.7,.1,.05,.15,0.]);groups=np.array([0,0,1,1,1])
    qs=[]
    for j in range(2):
        alg.mc_code=lambda h,j=j:(groups,j)
        qs.append(alg.transform(p,[1,2],dict(kind='mcmark'))[0])
    np.testing.assert_allclose(np.mean(qs,axis=0),p,atol=1e-12)

def test_mean_column_kl_identity_and_budget():
    from textgrain.core import keyed_table,block_probabilities,solve_coupling,entropy
    p=np.array([.4,.2,.3,.1]);alg=Algorithms(CFG,4)
    table=keyed_table(4,[1,2],alg.key,alg.wm);rho=block_probabilities(p,table.partition,2)
    result=solve_coupling(rho,table.costs,float(entropy(p)),.05)
    qs=[]
    for j in range(2):
        factor=np.divide(2*result.coupling[:,j],rho)
        qs.append(p*factor[table.partition])
    np.testing.assert_allclose(np.mean(qs,axis=0),p,atol=1e-12)
    assert np.mean([kl(q,p) for q in qs])==pytest.approx(result.entropy_loss,abs=1e-12)
    assert abs(result.achieved_beta-.05)<1e-5

def test_detector_repeat_mask_and_unknown_prefix():
    alg=Algorithms(CFG,5);d=alg.score([1]*12,'textgrain')
    assert d['n_scored']==1 and d['repeated_contexts']==9
    assert d==alg.score([1]*12,'textgrain')

def test_threshold_strict_ties_and_auc():
    scores=[0]*99+[1]
    cut=threshold(scores,.01)
    assert sum(x>cut for x in scores)==1
    assert auc([2,3],[0,1])==1
    assert auc([1],[1])==.5
    assert wilson(0,100)[1]>0


def test_near_degenerate_real_prefix_transport_is_feasible():
    from pathlib import Path
    z=np.load(Path(__file__).parent/'fixtures/transport_near_degenerate.npz')
    rho,costs=z['rows'],z['costs']
    assert rho.max()>.99999 and rho.min()<1e-10
    pi=unregularized(rho,costs)
    np.testing.assert_allclose(pi.sum(1),rho,atol=1e-12)
    np.testing.assert_allclose(pi.sum(0),np.full(16,1/16),atol=1e-12)
    assert np.all(pi>=0)
