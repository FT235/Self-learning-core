"""Frozen diagnostic verification; no tuning on the Step 3.8 manifest."""
from dataclasses import replace
from itertools import product
import numpy as np
import pytest
from scipy.stats import spearmanr
from run_step3_8_benchmark import (manifest, integrity, full_settings, short_run,
    evaluate_task, aligned, spearman, rho_bootstrap, delta_bootstrap, permutation_p,
    bootstrap_indices, gate_a, holm, PROFILES, Row, SHORT_ATTEMPTS, SHORT_WORK)
from selc.testbeds import Task, Ledger, prepare
from selc.meta_evolver import prior_audit, PriorMetaEvolver, MetaEvolver
from selc.discoverer import run_task


def test_legacy_integrity():
    assert integrity()==43

@pytest.mark.parametrize('x,y', [([1,2,3],[3,2,1]),([1,2,2,4],[4,2,1,3]),([1,2,3],[1,2,3])])
def test_spearman_matches_scipy(x,y):
    assert spearman(x,y)==pytest.approx(spearmanr(x,y).statistic)

def test_constant_reward_undefined():
    r,ci,n=rho_bootstrap(np.zeros((4,4)),np.arange(16).reshape(4,4),['x']*4,resamples=100)
    assert np.isnan(r) and np.isnan(ci).all() and n==0
    assert gate_a(r)=='UNDEFINED / NOT PASSED'

@pytest.mark.parametrize('x,expected',[(.60,'PASS'),(.599,'WEAK'),(.40,'WEAK'),(.399,'FAIL')])
def test_preregistered_gate(x,expected):
    assert gate_a(x)==expected

@pytest.mark.parametrize('d',[[1,2,3],[1,-1,3,0],[0,0,0],[4,-2,-3,5]])
def test_exact_permutation_symmetry(d):
    expected=np.mean([abs(np.dot(d,signs))>=abs(sum(d)) for signs in product((-1,1),repeat=len(d))])
    assert permutation_p(d)==expected==permutation_p(-np.asarray(d))

def test_bootstrap_preserves_task_clusters():
    ix=bootstrap_indices(['a']*4+['b']*4,resamples=100)
    assert ix.shape==(100,8) and np.all(ix[:,:4]<4) and np.all(ix[:,4:]>=4)
    x=np.arange(32).reshape(8,4)
    r,ci,n=rho_bootstrap(x,x,['a']*4+['b']*4,resamples=100)
    assert r==pytest.approx(1) and ci==pytest.approx((1,1)) and n==100
    assert delta_bootstrap(np.zeros(8),['a']*4+['b']*4,resamples=100)==(0,0)

def test_holm():
    assert holm([.03,.01,.05])==pytest.approx([.06,.03,.06])

@pytest.mark.parametrize('arm,p',[('sparse_linear','P1'),('quadratic_pair','P2')])
def test_short_exact_step37_parity(arm,p):
    t=Task('lotka',851); seed=913; prep=Ledger(62000); data=prepare(t,prep)
    a,ac,_=short_run(data,seed,p); b,bc,_=short_run(data,seed,'P0'); old=prior_audit(t,seed,arm)
    assert a-b==old.contrast and (sum(ac.values()),sum(bc.values()))==old.branch_work
    assert ac['N_attempt']<=SHORT_ATTEMPTS and sum(ac.values())<=SHORT_WORK

def test_matched_seed_full_run_and_freeze(monkeypatch):
    def forbidden(*args,**kwargs): raise AssertionError('Layer 3 invoked')
    monkeypatch.setattr(PriorMetaEvolver,'__init__',forbidden)
    monkeypatch.setattr(PriorMetaEvolver,'propose',forbidden)
    monkeypatch.setattr(PriorMetaEvolver,'verify_and_commit',forbidden)
    monkeypatch.setattr(MetaEvolver,'__init__',forbidden)
    t=Task('logistic',852); seed=918; rows,_=evaluate_task(t,seed)
    assert len(rows)==5 and {r.search_seed for r in rows}=={seed}
    for r in rows:
        direct=run_task(t,seed,**full_settings(r.profile),work_limit=100000,attempt_limit=96,verify_reserve=6000)
        assert (r.cost,r.success,r.counts)==(direct.discovery_cost,direct.success,direct.counts)
        assert all(a=='restart' for a,_ in r.short_history)
    k,q,c,s=aligned(rows[::-1]); assert k==(('logistic',852,918),) and q.shape==c.shape==s.shape==(1,5)
    assert c[0,0]==rows[0].cost
    with pytest.raises(ValueError): aligned(rows[:-1])
    with pytest.raises(ValueError): aligned(rows+[rows[0]])
    with pytest.raises(ValueError): aligned(rows[:-1]+[replace(rows[-1],search_seed=seed+1)])

def test_manifest():
    m=manifest(); assert m==manifest() and len(m)==16
    assert len({(t.family,t.seed) for t,s in m})==16
    assert all(sum(t.family==f for t,s in m)==4 for f in ('logistic','lotka','sphere','rosenbrock'))
