"""Step 3.4 checks; no success-rate assertion on sealed benchmark outcomes."""
from copy import deepcopy
import numpy as np
import pytest
from selc.foundation import var,const,binary,Budget,check_complexity,DomainError
from selc.testbeds import Task,Ledger,prepare,residual,certify
from selc.discoverer import (polynomial_tree,linear_seed,fit_candidate,ranked_population,Candidate,SearchState,ACTIONS,UNIFORM,rng_factory,step,run_task)
from selc.meta_evolver import (GLOBAL_CONTEXT,context,population_quality,audit_pair,balanced_training_probe,MetaEvolver)

def test_generic_polynomial_generation():
    rng=np.random.default_rng(14)
    for f in ('logistic','lotka','sphere','rosenbrock'):
        t=Task(f,13)
        for _ in range(40):
            rules=tuple(polynomial_tree(t.terminals,rng) for _ in range(t.outputs))
            certify(t,rules)
            assert all(check_complexity(e) for e in rules)

def test_data_fitted_seed_and_charged_ast():
    t=Task('logistic',7); l=Ledger(30000); d=prepare(t,l)
    x=var('x'); r=(binary('+',binary('*',const(0),x),binary('*',const(0),binary('*',x,x))),)
    initial=np.mean(residual(d,r,'fit',l)**2); l.charge('N_attempt'); before=l.counts['N_AST']
    v=linear_seed(d,r,l); assert l.counts['N_AST']>before
    assert np.mean(residual(d,v,'fit',l)**2)<initial
    certify(t,v)

def test_fit_seed_budget_and_select_isolation():
    x=var('x'); rules=(binary('*',const(0),x),); t=Task('logistic',3)
    l=Ledger(30000,{'N_attempt':2}); d=prepare(t,l); l.charge('N_attempt'); c=fit_candidate(d,rules,np.random.default_rng(4),l,fit_trials=9)
    assert c is not None and l.counts['N_attempt']==2
    # The same fit seed is obtained even if selection observations differ.
    from selc.testbeds import Prepared
    v=linear_seed(d,rules,Ledger(30000)); w=linear_seed(Prepared(t,d.fit,d.select+10),rules,Ledger(30000)); assert v==w

def sample():
    x=var('x'); a=Candidate((binary('*',x,const(1)),),.3,14,20,4); b=Candidate((x,),.4,3,14,2); return SearchState([a,b],[],a,1)

def test_pareto_rank_retains_diversity():
    s=sample(); a,b=s.population; c=Candidate((const(0),),.5,20,21,5)
    assert ranked_population([a,b,c],3,lambda x:x.error)==[a,b,c]
    assert ranked_population([a,b,c],2,lambda x:x.error)==[a,b]

def test_continuous_quality_bounded_and_dense():
    s=sample(); q=population_quality(s,.1); assert 0<q<1
    s.population[1]=Candidate((var('x'),),.39,3,14,2)
    assert population_quality(s,.1)>q and s.best.error==.3
    assert population_quality(SearchState(),.1)==0

def test_global_context_ignores_quality_and_population_size():
    s=sample(); assert context(s)==GLOBAL_CONTEXT
    s.population.append(s.population[0]); s.best=None
    assert context(s)==GLOBAL_CONTEXT and context(SearchState())!=GLOBAL_CONTEXT

def test_long_pair_symmetry_isolation_and_exact_branch_cost():
    t=Task('logistic',3); d=prepare(t,Ledger(30000)); s=sample(); old=deepcopy(s)
    a=audit_pair(s,d,'point','restart',UNIFORM,17,9000,Budget(18000)); b=audit_pair(s,d,'restart','point',UNIFORM,17,9000,Budget(18000))
    assert s==old and a.contrast==pytest.approx(-b.contrast) and a.actual==sum(a.counts.values())<=a.reserved
    assert a.counts['N_attempt']==16 and a.reserved==18000

def test_balanced_preassignment_and_caps():
    m=MetaEvolver(); t=Task('logistic',18)
    counts,work,a=balanced_training_probe(t,7,m,'point')
    assert sum(counts.values())<=work<=80000 and counts['N_attempt']<=32
    assert all(k[0]==GLOBAL_CONTEXT and k[1]=='point' for k in m.evidence)
    if a is not None: assert a.actual==sum(a.counts.values()) and a.counts['N_attempt']<=16
    with pytest.raises(ValueError): balanced_training_probe(t,7,m,'point')

def test_sparse_global_evidence_cannot_commit():
    m=MetaEvolver();
    for j,e in enumerate(m.environments): m.record((e,j),e,GLOBAL_CONTEXT,'point',.9)
    assert not m.propose()[0] and not m.policies
    np.testing.assert_array_equal(m.policy(sample()),UNIFORM)

@pytest.mark.parametrize('f,scale',[('sphere',1e-10),('rosenbrock',1e10)])
def test_discovery_affine_invariance(f,scale):
    a=run_task(Task(f,8),19,work_limit=30000,attempt_limit=12)
    b=run_task(Task(f,8,objective_scale=scale,objective_offset=.125*scale),19,work_limit=30000,attempt_limit=12)
    assert a.counts==b.counts and a.success==b.success and a.state.best.rules==b.state.best.rules
    assert a.error==pytest.approx(b.error,abs=1e-10)
