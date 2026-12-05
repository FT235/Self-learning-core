"""Prior-arm verification, independent of benchmark task seeds."""
import numpy as np
import pytest
from types import SimpleNamespace
from selc.discoverer import (PRIOR_PROFILES, GrammarPrior, prior_restart, generate,
    SearchState, rng_factory, run_task, paths, at, GRID)
from selc.foundation import check_complexity
from selc.meta_evolver import PriorMetaEvolver, prior_audit, PRIOR_ENVIRONMENTS
from selc.testbeds import Task

@pytest.mark.parametrize('profile',list(PRIOR_PROFILES))
def test_prior_normalization(profile):
    p=PRIOR_PROFILES[profile]
    assert all(len(v)==2 and min(v)>0 and sum(v)==1 for v in p.distributions.values())
    assert p.polynomial==.65
    with pytest.raises(ValueError): GrammarPrior(.65,0.,.8,.8)
    with pytest.raises(ValueError): GrammarPrior(.65,.4,float('nan'),.8)

@pytest.mark.parametrize('profile',list(PRIOR_PROFILES))
@pytest.mark.parametrize('family',['logistic','lotka','sphere','rosenbrock'])
def test_prior_grammar_ceiling(profile,family):
    t=Task(family,819)
    for k in range(64):
        rules=prior_restart(profile)(t,rng_factory(911)(1,k),k)
        assert len(rules)==t.outputs
        for e in rules:
            assert check_complexity(e) and e.depth<=5 and e.nodes<=11
            # Weighted monomial roots have at most two degree<=2 terms;
            # recursive production is bounded depth 3, hence no larger tree.
            for p in paths(e):
                node=at(e,p)
                if node.op=='const': assert node.value in GRID
                if node.op=='var': assert node.value in t.terminals
            if e.depth>3:
                terms=e.args if e.op=='+' else (e,)
                assert len(terms)<=2
                for term in terms:
                    assert term.op=='*' and term.args[0].op=='const'
                    monomial=term.args[1]
                    assert monomial.op=='var' or (monomial.op=='*' and all(v.op=='var' for v in monomial.args))


def test_fixed_prior_exact_legacy():
    t=Task('lotka',837)
    for k in range(40):
        assert prior_restart('fixed')(t,rng_factory(77)(1,k),k)==generate(SearchState(),t,'restart',rng_factory(77)(1,k))
    a=run_task(t,77,method='prior',attempt_limit=20)
    b=run_task(t,77,method='prior',prior_profile='fixed',attempt_limit=20)
    assert a==b

@pytest.mark.parametrize('arm',['sparse_linear','quadratic_pair'])
def test_actual_pair_and_budget(arm):
    t=Task('lotka',811)
    a=prior_audit(t,98,arm); b=prior_audit(t,98,arm)
    assert a==b and -1<=a.contrast<=1
    assert a.actual==sum(a.counts.values())<=a.charged<=80000
    assert a.reserved==18000 and max(a.branch_work)<=9000 and a.counts['N_attempt']<=16
    with pytest.raises(ValueError): prior_audit(t,98,arm,attempt_limit=15)
    with pytest.raises(ValueError): prior_audit(Task('rosenbrock',811),98,arm)


def test_prior_scale_invariance():
    a=prior_audit(Task('sphere',811),98,'quadratic_pair')
    b=prior_audit(Task('sphere',811,objective_scale=1e4),98,'quadratic_pair')
    assert a.counts==b.counts and a.contrast==pytest.approx(b.contrast,abs=1e-10)


def test_gate_abstains_with_no_or_sparse_evidence():
    m=PriorMetaEvolver()
    m.record(Task('sphere',9),'sparse_linear',1.)
    with pytest.raises(ValueError): m.record(Task('sphere',9),'quadratic_pair',1.)
    with pytest.raises(ValueError): m.record(Task('rosenbrock',9),'sparse_linear',1.)
    proposal,diag=m.propose()
    assert proposal is None and not any(d['eligible'] for d in diag.values())
    assert m.profile=='fixed' and m.audit_log[-1]['event']=='abstain'
    with pytest.raises(ValueError): m.verify_and_commit('sparse_linear',[],100000,96)
    with pytest.raises(ValueError): m.propose()


def qualified():
    m=PriorMetaEvolver()
    for e in PRIOR_ENVIRONMENTS:
        for k in range(3000): m.record(Task(e,k),'sparse_linear',.4)
    proposal,diag=m.propose()
    assert proposal=='sparse_linear' and diag[proposal]['eligible'] and m.profile=='fixed'
    return m,proposal


def dummy_runner(t,s,*,method,prior_profile,work_limit,attempt_limit):
    new=prior_profile!='fixed'
    return SimpleNamespace(success=new,attempt_cost=1 if new else attempt_limit,discovery_cost=1 if new else work_limit,actual_work=1)


def test_independent_gate_rejects_and_logs_rollback():
    m,p=qualified()
    with pytest.raises(ValueError): m.verify_and_commit('quadratic_pair',[],100000,96)
    with pytest.raises(ValueError): m.verify_and_commit(p,[(Task(e,0),7) for e in PRIOR_ENVIRONMENTS],100000,96)
    ok,_,details=m.verify_and_commit(p,[(Task(e,5000),7) for e in PRIOR_ENVIRONMENTS],100000,96,runner=dummy_runner)
    assert not ok and m.profile=='fixed' and m.audit_log[-1]['event']=='rollback'
    assert all(not x[1] for x in details)
    with pytest.raises(ValueError): m.verify_and_commit(p,[],100000,96)


def test_positive_fixture_commit_fallback_audit():
    m,p=qualified()
    # Synthetic maximally favorable outcomes exercise the real strict LCB gate.
    val=[(Task(e,k),7) for e in PRIOR_ENVIRONMENTS for k in range(5000,5200)]
    ok,_,details=m.verify_and_commit(p,val,100000,96,runner=dummy_runner)
    assert ok and all(x[1] for x in details) and m.profile==p
    assert m.profile_for(Task('sphere',33))==p
    assert m.profile_for(Task('rosenbrock',33))=='fixed'
    assert [x['event'] for x in m.audit_log]==['initial','candidate','candidate','proposal','commit']
    assert m.audit_log[-1]['weights']==PRIOR_PROFILES[p].weights
    log=m.audit_log; log.clear(); assert m.audit_log


def test_heterogeneity_gate_rejects_even_positive_effects():
    m=PriorMetaEvolver()
    for e in PRIOR_ENVIRONMENTS:
        for k in range(3000): m.record(Task(e,k),'sparse_linear',.2 if e=='sphere' else .5)
    p,diag=m.propose()
    assert p is None and not diag['sparse_linear']['eligible']
