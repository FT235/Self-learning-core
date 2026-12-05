"""Step 3.2 integration/negative fixtures; no benchmark superiority assumed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from selc.foundation import var,const,binary,DomainError,BudgetExceeded,Budget,check_complexity
from selc.testbeds import Task,Ledger,COUNTERS,prepare,residual,ast_value,certify
from selc.discoverer import (ACTIONS,UNIFORM,Candidate,SearchState,generate,step,run_task,rng_factory,pareto_front,code_length,legal_actions,fit_candidate,coefficient_variant)
from selc.meta_evolver import MetaEvolver,audit_pair,context,training_probe

@pytest.mark.parametrize('family,scales',[('logistic',(1000.,)),('lotka',(.001,1000.))])
def test_ode_unit_invariance(family,scales):
    a=Task(family,7); b=Task(family,7,state_scale=scales,time_scale=3600.)
    x,y=Ledger(20000),Ledger(20000)
    np.testing.assert_allclose(a.observations('fit',x),b.observations('fit',y),atol=1e-14)
    assert x.counts==y.counts and x.counts['N_ODE']>0
    da,db=prepare(a,x),prepare(b,y)
    rules=tuple(const(0) for _ in range(a.outputs))
    np.testing.assert_allclose(residual(da,rules,'select',x),residual(db,rules,'select',y),atol=1e-14)
    assert x.counts==y.counts

@pytest.mark.parametrize('family',['sphere','rosenbrock'])
@pytest.mark.parametrize('scale',[1e-12,1e12])
def test_optimizer_scale_invariance(family,scale):
    a,b=Task(family,8),Task(family,8,objective_scale=scale,objective_offset=.125*scale)
    x,y=Ledger(20000),Ledger(20000); rule=(binary('*',const(-.25),var('g')),)
    np.testing.assert_allclose(residual(prepare(a,x),rule,'fit',x),residual(prepare(b,y),rule,'fit',y),atol=1e-10)
    assert x.counts==y.counts and x.counts['N_f']>0

@pytest.mark.parametrize('family',['logistic','lotka','sphere','rosenbrock'])
def test_budget_caps_all_testbeds(family):
    r=run_task(Task(family,4),7,work_limit=12000,attempt_limit=5,verify_reserve=3000)
    assert r.actual_work==sum(r.counts.values())<=12000
    assert r.counts['N_attempt']<=5 and r.discovery_cost<=12000
    if not r.success: assert r.discovery_cost==12000 and r.attempt_cost==5

@pytest.mark.parametrize('key',COUNTERS)
def test_atomic_counter_caps(key):
    l=Ledger(2,{key:1}); l.charge(key)
    with pytest.raises(BudgetExceeded): l.charge(key)
    assert l.counts[key]==1 and l.spent==1


def test_exact_ast_accounting_and_invalid_domain():
    e=binary('*',const(2),var('x')); l=Ledger(100)
    np.testing.assert_array_equal(ast_value(e,{'x':[1,2,3]},{'x':(-4,4)},l),[2,4,6]); assert l.counts['N_AST']==9
    with pytest.raises(DomainError): ast_value(e,{'x':[5]},{'x':(-4,4)},l)
    assert l.counts['N_AST']==9
    with pytest.raises(DomainError): certify(Task('logistic',1),(binary('/',var('x'),var('x')),))


def test_exact_ode_rhs_and_ast_counts():
    t=Task('logistic',3); l=Ledger(10000); p=prepare(t,l); b=l.counts.copy()
    residual(p,(const(0),),'fit',l)
    assert l.counts['N_ODE']-b['N_ODE']==32 and l.counts['N_AST']-b['N_AST']==32


def test_exact_optimizer_query_counts():
    t=Task('sphere',1); l=Ledger(10000); p=prepare(t,l)
    residual(p,(const(0),),'fit',l)
    assert l.counts['N_f']==2*(3+5*(2*2+1))
    assert l.counts['N_AST']==2*5*2


def sample_state():
    x=var('x'); a=Candidate((binary('*',x,const(1)),),.3,14,20,4); b=Candidate((x,),.4,3,14,2)
    return SearchState([a,b],[],a,1)

@pytest.mark.parametrize('action',ACTIONS)
def test_five_actions(action):
    s=sample_state(); t=Task('logistic',1); before=deepcopy(s)
    out=generate(s,t,action,np.random.default_rng(7)); assert len(out)==1 and out[0].nodes>0
    assert s==before
    if action=='delete': assert out[0].nodes<3


def test_bloat_invalid_and_pareto():
    t=Task('logistic',1); x=var('x')
    for _ in range(6): x=binary('+',x,var('x'))
    assert not check_complexity(x)
    with pytest.raises(DomainError): certify(t,(x,))
    a,b=sample_state().population; c=Candidate((const(0),),.5,20,21,5)
    assert pareto_front([a,b,c])==[a,b]
    assert code_length(a.rules[0],1)>code_length(b.rules[0],1)


def test_coefficient_attempts_and_mdl():
    t=Task('logistic',3); l=Ledger(20000); p=prepare(t,l); l.charge('N_attempt')
    c=fit_candidate(p,(const(0),),np.random.default_rng(4),l)
    assert l.counts['N_attempt']==2 and c.mdl>c.bits and c.run_work>0


def test_discoverer_invalid_charged_and_legal_mask():
    t=Task('logistic',3); l=Ledger(10000); p=prepare(t,l); s=SearchState()
    assert legal_actions(s)==('restart',)
    with pytest.raises(ValueError): step(s,p,UNIFORM,rng_factory(5),l,forced='delete')
    assert l.counts['N_attempt']==0
    step(s,p,UNIFORM,rng_factory(5),l,forced='restart')
    assert l.counts['N_attempt']>=1 and len(s.history)==1
    assert all(check_complexity(e) for c in s.population for e in c.rules)


def test_paired_real_engine_isolation_order_and_budget():
    t=Task('logistic',1); p=prepare(t,Ledger(10000)); s=sample_state(); original=deepcopy(s)
    b=Budget(8000); a=audit_pair(s,p,'delete','restart',UNIFORM,5,4000,b)
    reverse=audit_pair(s,p,'restart','delete',UNIFORM,5,4000,Budget(8000))
    same=audit_pair(s,p,'delete','delete',UNIFORM,5,4000,Budget(8000))
    assert s==original and b.spent==8000 and a.actual==sum(a.counts.values())<=a.reserved
    assert a.contrast==pytest.approx(-reverse.contrast) and same.contrast==0


def test_meta_duplicate_task_rejected_and_sparse_abstention():
    m=MetaEvolver(('logistic','lotka')); z=context(sample_state()); m.record(('logistic',1),'logistic',z,'delete',.5)
    with pytest.raises(ValueError): m.record(('logistic',1),'logistic',z,'delete',.5)
    p,d=m.propose(); assert not p and d[z]['eligible']==0
    np.testing.assert_array_equal(m.policy(sample_state()),UNIFORM)


def supported_proposal(m,z):
    for e in m.environments:
        for a in z[0]:
            if a!='restart': m.evidence[z,a,e]=[.6 if a=='delete' else 0.]*30000
    return m.propose()

def test_meta_probability_floor_and_context_fallback():
    m=MetaEvolver(('logistic','lotka'),tolerance=.2); s=sample_state(); z=context(s)
    # Populate independent analytic contrast fixture for every legal action,
    # with a positive deletion effect and precisely estimated null alternatives.
    for e in m.environments:
        for a in z[0]:
            if a!='restart': m.evidence[z,a,e]=[.6 if a=='delete' else 0.]*30000
    p,d=m.propose(); assert z in p and d[z]['robust_gain']>0
    assert p[z][ACTIONS.index('delete')]>UNIFORM[ACTIONS.index('delete')]
    assert p[z].sum()==pytest.approx(1) and min(p[z])>=.02
    m.policies.update(p); np.testing.assert_array_equal(m.policy(SearchState()),UNIFORM)


def test_rejected_update_rolls_back_with_real_validation():
    m=MetaEvolver(('logistic','lotka'),tolerance=.2); s=sample_state(); z=context(s); proposals,_=supported_proposal(m,z)
    old=deepcopy(m.policies)
    ok,pairs,detail=m.verify_and_commit(proposals,[(Task(e,900),10) for e in m.environments],12000,4)
    assert not ok and len(pairs)==2 and m.policies==old and all(not x[1] for x in detail)
    with pytest.raises(ValueError): m.verify_and_commit(proposals,[(Task(e,900),10) for e in m.environments],12000,4)


def test_positive_policy_gate_fixture_and_negative_transfer():
    m=MetaEvolver(('logistic','lotka'),tolerance=.2); z=context(sample_state()); proposals,_=supported_proposal(m,z); p=proposals[z]
    def runner(t,seed,policy,work_limit,attempt_limit):
        active=policy(sample_state())[2]>.2+1e-6
        return SimpleNamespace(success=bool(active),attempt_cost=1 if active else attempt_limit,discovery_cost=1 if active else work_limit)
    tasks=[(Task(e,i),i) for e in m.environments for i in range(100)]
    ok,_,_=m.verify_and_commit(proposals,tasks,100,10,runner=runner); assert ok
    np.testing.assert_array_equal(m.policy(sample_state()),p)
    # Opposite causal effects cannot enter shared priors even with lots of evidence.
    n=MetaEvolver(('logistic','lotka'),tolerance=.2)
    n.evidence[z,'delete','logistic']=[.6]*30000; n.evidence[z,'delete','lotka']=[-.6]*30000
    assert not n.propose()[0]


def test_training_probe_counts_and_no_saved_equations():
    m=MetaEvolver(('logistic','lotka')); counts,work,a=training_probe(Task('logistic',3),20,m,20000,14,2500)
    assert sum(counts.values())<=work<=20000 and counts['N_attempt']<=14
    assert all(isinstance(v,float) for values in m.evidence.values() for v in values)


def test_reproducibility_and_disjoint_splits():
    t=Task('sphere',5); assert not np.array_equal(t.starts('fit'),t.starts('test'))
    a=run_task(t,11,work_limit=12000,attempt_limit=6,verify_reserve=3000); b=run_task(t,11,work_limit=12000,attempt_limit=6,verify_reserve=3000)
    assert (a.success,a.error,a.counts)==(b.success,b.error,b.counts)


def test_unapproved_proposal_rejected():
    m=MetaEvolver(('logistic','lotka')); z=context(sample_state())
    with pytest.raises(ValueError,match='causal authorization'):
        m.verify_and_commit({z:np.array([.15,.15,.4,.15,.15])},[],12000,4)
    assert not m.policies
