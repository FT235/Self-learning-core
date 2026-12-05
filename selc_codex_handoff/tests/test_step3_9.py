from dataclasses import replace
import numpy as np
import pytest
from scipy.stats import kendalltau,spearmanr
from run_step3_9_benchmark import (integrity,manifest,trajectory,twed,rpdr,kendall_tau_b,correlation_bootstrap,aligned,gate_a2,positive_control)
from run_step3_8_benchmark import full_settings,PROFILES
from selc.discoverer import run_task
from selc.meta_evolver import MetaEvolver,PriorMetaEvolver
from selc.testbeds import Task

def test_integrity_and_manifest():
    assert integrity()==50
    m=manifest(); assert m==manifest() and len(m)==16 and len({(t.family,t.seed) for t,s in m})==16

@pytest.mark.parametrize('fn',[twed,rpdr])
@pytest.mark.parametrize('e',[[float('inf'),4,2,1,.5,.4,.2,.1],[4,4,4,4,4,4,4,4],[float('inf')]*8,[0]*8,[.1,1,2,3,4,5,6,7]])
def test_reward_scale_and_bounds(fn,e):
    v=fn(e,.001)
    assert -1<=v<=1
    for factor in (1e-12,1e12): assert fn(np.array(e)*factor,.001*factor)==pytest.approx(v,abs=1e-12)

@pytest.mark.parametrize('x,y',[([1,2,3],[3,2,1]),([1,2,2,4],[4,2,1,3]),([1,2,3],[1,2,3]),([1,1,1],[3,2,1])])
def test_kendall_matches_scipy(x,y):
    assert kendall_tau_b(x,y)==pytest.approx(kendalltau(x,y).statistic,nan_ok=True)

def test_bootstrap_matches_expansion():
    from run_step3_9_benchmark import tau_values,weighted_spearman
    x=np.array([[1,2,2],[3,4,1],[0,5,3.]]); y=np.array([[0,0,1],[3,2,1],[1,0,2.]])
    w=np.array([[2,0,1],[1,1,1],[0,3,0]])
    for i,weights in enumerate(w):
        ix=np.repeat(np.arange(len(x)),weights); a=x[ix].ravel(); b=y[ix].ravel()
        assert tau_values(x,y,w)[i]==pytest.approx(kendalltau(a,b).statistic,nan_ok=True)
        assert weighted_spearman(x,y,w)[i]==pytest.approx(spearmanr(a,b).statistic,nan_ok=True)
    z=correlation_bootstrap(x,y,['f']*3,resamples=100); assert z[0][0]==pytest.approx(kendalltau(x.ravel(),y.ravel()).statistic)

@pytest.mark.parametrize('family,profile',[('logistic','P0'),('lotka','P2'),('sphere','Uniform'),('rosenbrock','Sobol'),('logistic','P1')])
def test_trajectory_legacy_parity(family,profile):
    t=Task(family,991); seed=117; r=trajectory(t,seed,profile)
    old=run_task(t,seed,**full_settings(profile),work_limit=100000,attempt_limit=96,verify_reserve=6000)
    assert (r.success,r.cost,r.terminal_counts,r.terminal_error,r.heldout_error)==(old.success,old.discovery_cost,old.counts,old.error,old.heldout_error)
    assert len(r.errors)==len(r.qualities)==len(r.work_trace)==96
    assert all(a>=b for a,b in zip(r.errors,r.errors[1:]))
    assert all(a<=b for a,b in zip(r.work_trace,r.work_trace[1:]))
    assert r.terminal_actual<=r.total_actual<=100000
    assert r.observed_attempts==r.trace_counts['N_attempt']
    if r.observed_attempts<96: assert len(set(r.errors[r.observed_attempts-1:]))==1

def test_freeze_and_alignment(monkeypatch):
    def forbidden(*a,**k): raise AssertionError('learning forbidden')
    for cls in (MetaEvolver,PriorMetaEvolver): monkeypatch.setattr(cls,'__init__',forbidden)
    monkeypatch.setattr(PriorMetaEvolver,'verify_and_commit',forbidden)
    rows=[trajectory(Task('logistic',222),333,p) for p in PROFILES]
    keys,x,y,c,s=aligned(rows); assert x.shape==(1,4,3,3) and y.shape==(1,4)
    with pytest.raises(ValueError): aligned(rows[:-1])
    with pytest.raises(ValueError): aligned(rows+[rows[0]])
    with pytest.raises(ValueError): aligned(rows[:-1]+[replace(rows[-1],search_seed=334)])

def test_gate_requires_lotka_and_both_views():
    strong=((.7,.1,.9,10000),(.7,.1,.9,10000)); bad=((-0.1,-.5,.3,10000),(-.1,-.5,.3,10000))
    d={(v,f):strong for v in ('all','solvable') for f in ('lotka','logistic')}
    assert gate_a2(d); d['solvable','lotka']=bad; assert not gate_a2(d)
    del d['all','lotka']; assert not gate_a2(d)

def test_positive_control_n16_floor():
    m,r,ci,p=positive_control(np.ones(16)); assert m==1 and ci[0]<.02 and p==2**-15
