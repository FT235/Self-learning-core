"""Step 3.5 tests: exact bound formula, finite Bernoulli coverage fixtures,
separated trajectory design, worst-trajectory selection and unchanged gates."""
import math
from itertools import product
import numpy as np
import pytest
from scipy.stats import binom
from selc.causal import empirical_bernstein_radius, empirical_bernstein_ci, bounded_ci, transfer_eligible
from selc.foundation import const, var, binary, BudgetExceeded
from selc.testbeds import Task, Ledger, prepare, residual, trajectory_mse
from selc.discoverer import fit_candidate, search_error, error, ode_regularized_mdl, UNIFORM, ACTIONS, SearchState, Candidate, run_task
from selc.meta_evolver import MetaEvolver, GLOBAL_CONTEXT


def test_bernstein_exact_two_sided_range_and_unbiased_variance():
    d=np.array([-.75,.125,.25,.5]); alpha=.05
    v=sum((d-d.mean())**2)/(len(d)-1)
    r=math.sqrt(2*v*math.log(4/alpha)/len(d))+14*math.log(4/alpha)/(3*(len(d)-1))
    assert empirical_bernstein_radius(d,alpha)==pytest.approx(r,rel=1e-14)
    assert empirical_bernstein_ci(d,alpha)==(max(-1,d.mean()-r),min(1,d.mean()+r))


def test_variance_sensitivity_and_range_correction():
    n=512; low=np.zeros(n); high=np.tile([-1.,1.],n//2)
    r0=empirical_bernstein_radius(low); r1=empirical_bernstein_radius(high)
    assert 0<r0<r1
    assert r0<math.sqrt(2*math.log(2/.05)/n)
    # Small n with zero variance is NOT perfect knowledge.
    assert empirical_bernstein_ci([1.]*16,.05/30)==(-1.,1.)


@pytest.mark.parametrize('d',[[],[.9]])
def test_insufficient_samples_abstain(d):
    assert math.isinf(empirical_bernstein_radius(d))
    assert empirical_bernstein_ci(d)==(-1.,1.)


@pytest.mark.parametrize('d,alpha',[([1.01],.05),([float('nan')],.05),([[.1]],.05),([.1],0),([.1],1)])
def test_bernstein_rejects_invalid_inputs(d,alpha):
    with pytest.raises(ValueError): empirical_bernstein_ci(d,alpha)


def test_bernstein_exact_finite_binomial_coverage():
    # Exact distribution enumeration, no Monte Carlo luck or normal approximation.
    # D=2*Bernoulli(p)-1. These fixtures check coverage; theorem establishes general validity.
    for n,alpha in product((16,64,256,1024),(.05,.05/30)):
        k=np.arange(n+1); means=2*k/n-1
        # Compute the intervals from the actual implementation at every outcome.
        bounds=np.array([empirical_bernstein_ci(np.r_[np.ones(j),-np.ones(n-j)],alpha) for j in k])
        for p in (.001,.01,.05,.2,.5,.8,.95,.99,.999):
            mu=2*p-1; misses=(bounds[:,0]>mu)|(bounds[:,1]<mu)
            assert binom.pmf(k,n,p)[misses].sum()<=alpha+1e-12


@pytest.mark.parametrize('family',('logistic','lotka'))
def test_two_separated_trajectories_and_worst_case_search(family):
    t=Task(family,31); l=Ledger(30000); p=prepare(t,l)
    for split in ('fit','select'):
        obs=getattr(p,split)
        assert obs.shape==(2,5,t.outputs)
        assert np.all(np.abs(obs[0,0]-obs[1,0])>=.27)
        assert not obs.flags.writeable
    assert not np.array_equal(p.fit[:,0],p.select[:,0])
    assert not np.array_equal(p.fit[:,0],t.starts('test'))
    if family=='lotka':
        assert np.prod(p.fit[0,0]-p.fit[1,0])<0
        assert np.prod(p.select[0,0]-p.select[1,0])>0
    # Mean would accept one badly fit trajectory. Worst trajectory rejects it.
    r=np.zeros((2,5,t.outputs)); r[1,1:]=.04
    assert error(t,r.ravel())<t.threshold<search_error(t,r.ravel())
    assert trajectory_mse(t,r.ravel())[0]==0
    rules=tuple(const(0) for _ in range(t.outputs)); before=l.counts.copy()
    r=residual(p,rules,'fit',l)
    assert l.counts['N_ODE']-before['N_ODE']==32
    assert l.counts['N_AST']-before['N_AST']==32*t.outputs
    assert search_error(t,r)==pytest.approx(max(trajectory_mse(t,r)))
    # Coefficient selection and model ranking actually consume the new score.
    l.charge('N_attempt'); c=fit_candidate(p,rules,np.random.default_rng(7),l,fit_trials=1)
    rsel=residual(p,rules,'select',l)
    assert c.error==pytest.approx(max(trajectory_mse(t,rsel)))
    assert c.mdl==pytest.approx(ode_regularized_mdl(c.bits,rsel))
    assert c.mdl>=2*c.bits


def test_multitrajectory_budget_charged_and_invariance():
    t=Task('lotka',9); s=Task('lotka',9,state_scale=(.001,1000.),time_scale=60.)
    a,b=Ledger(30000),Ledger(30000); x,y=prepare(t,a),prepare(s,b)
    rules=(const(0),const(0)); ra=residual(x,rules,'select',a); rb=residual(y,rules,'select',b)
    np.testing.assert_allclose(ra,rb,atol=1e-14); assert a.counts==b.counts
    with pytest.raises(BudgetExceeded): residual(x,rules,'fit',Ledger(31))


def test_lotka_true_vector_field_generalizes_to_both_trajectories():
    # Oracle used ONLY in a unit test fixture, not in candidate search.
    t=Task('lotka',22); a,b,c,d=t.parameters(); x,y=var('x'),var('y'); xy=binary('*',x,y)
    rule=(binary('+',binary('*',const(float(a)),x),binary('*',const(float(-b)),xy)),
          binary('+',binary('*',const(float(c)),xy),binary('*',const(float(-d)),y)))
    l=Ledger(30000); p=prepare(t,l)
    for split in ('fit','select','test'):
        assert search_error(t,residual(p,rule,split,l))<1e-8


def test_bernstein_meta_uses_same_strict_gate_and_untested_actions_unknown():
    m=MetaEvolver(('logistic','sphere'),interval_method='bernstein')
    for e in m.environments:
        for j in range(16): m.record((e,j),e,GLOBAL_CONTEXT,'delete',1.)
    proposals,diag=m.propose(); assert proposals=={} and diag[GLOBAL_CONTEXT]['eligible']==0
    assert m.effect_interval([], .05)==(-1.,1.)
    assert m.effect_interval([.6]*16,.05)==empirical_bernstein_ci([.6]*16,.05)
    assert not m.verify_and_commit(proposals,[],1000,10)[0]
    assert not m.policies


def test_bernstein_proposal_requires_independent_commit_and_outside_family_fallback():
    m=MetaEvolver(('logistic','sphere'),interval_method='bernstein')
    for e in m.environments:
        for a in ACTIONS[:-1]: m.evidence[GLOBAL_CONTEXT,a,e]=[.6 if a=='delete' else 0.]*12000
    p,_=m.propose(); assert GLOBAL_CONTEXT in p and not m.policies
    c=Candidate((binary('*',var('x'),const(1)),),.3,14,20,4)
    s=SearchState([c,Candidate((var('x'),),.4,3,14,2)])
    from types import SimpleNamespace
    # Validation still uses strict original policy-level Hoeffding gate.
    def no_gain(*args,**kwargs): return SimpleNamespace(success=True,attempt_cost=5,discovery_cost=10)
    ok,_,_=m.verify_and_commit(p,[(Task(e,900),10) for e in m.environments],100,10,runner=no_gain)
    assert not ok and not m.policies
    # A committed preference in a supported environment never transfers to Rosenbrock.
    m.policies[GLOBAL_CONTEXT]=p[GLOBAL_CONTEXT]
    np.testing.assert_array_equal(m.policy_for(Task('rosenbrock',1))(s),UNIFORM)
    np.testing.assert_array_equal(m.policy_for(Task('sphere',1))(s),p[GLOBAL_CONTEXT])
