"""Deterministic structural arbitration fixtures; no held-out benchmark seeds."""
import numpy as np
import pytest
from selc.discoverer import (ACTIONS, ARBITRATION_MODES, GRAMMAR_DIM, GRID,
    SearchState, arbitration_action, decode_grammar, decode_rules, sobol_points,
    uniform_restart, run_task, paths, at, rng_factory, generate)
from selc.foundation import check_complexity
from selc.testbeds import Task, COUNTERS


def test_sobol_determinism_and_prefix():
    a=sobol_points(987,2,32)
    assert np.array_equal(a,sobol_points(987,2,32))
    assert np.array_equal(a[:13],sobol_points(987,2,13))
    assert not np.array_equal(a,sobol_points(988,2,32))
    assert a.shape==(32,2*GRAMMAR_DIM)
    assert np.all((a>=0)&(a<1))


def test_sobol_dyadic_marginal_coverage():
    x=sobol_points(987,2,32)
    # Every coordinate occupies each of 32 dyadic bins exactly once.
    assert np.array_equal(np.sort((32*x).astype(int),axis=0),np.tile(np.arange(32)[:,None],(1,x.shape[1])))
    # Root production of each scalar output balanced across a complete net.
    assert np.all(np.sum(x[:,::GRAMMAR_DIM]<.5,axis=0)==16)


@pytest.mark.parametrize('family',['logistic','lotka','sphere','rosenbrock'])
def test_decoder_grammar_and_coefficients(family):
    task=Task(family,771)
    for point in sobol_points(555,task.outputs,64):
        rules=decode_rules(task,point)
        assert len(rules)==task.outputs
        for tree in rules:
            assert check_complexity(tree)
            for p in paths(tree):
                node=at(tree,p)
                if node.op=='const': assert node.value in GRID
                if node.op=='var': assert node.value in task.terminals
    # Domain certification is still performed by the original fitter, not
    # by the decoder: a grammatically valid division may be inadmissible.


def test_uniform_and_sobol_share_decoder():
    t=Task('lotka',772); seed=412
    assert uniform_restart(t,rng_factory(seed)(1,0),0)==decode_rules(t,rng_factory(seed)(1,0).random(GRAMMAR_DIM*t.outputs))
    with pytest.raises(ValueError): decode_grammar(('x',),np.ones(GRAMMAR_DIM))
    with pytest.raises(ValueError): decode_rules(t,np.zeros(GRAMMAR_DIM))


def test_prior_is_exact_legacy_restart_distribution():
    # No task-dependent family label is needed by the generator except the
    # shared terminal vocabulary and output arity.
    for family in ('logistic','lotka','sphere','rosenbrock'):
        t=Task(family,773)
        for k in range(32):
            a,p=arbitration_action(SearchState(),'prior')
            assert a=='restart'
            rules=generate(SearchState(),t,a,rng_factory(41)(1,k))
            assert all(check_complexity(e) for e in rules)
    t=Task('sphere',773)
    a=run_task(t,412,method='prior',work_limit=26000,attempt_limit=20)
    b=run_task(t,412,method='random',work_limit=26000,attempt_limit=20)
    assert (a.counts,a.success,a.error,a.state.history)==(b.counts,b.success,b.error,b.state.history)


@pytest.mark.parametrize('method,allowed,bootstrap',[('mutation',{'replace','point','delete'},1),('crossover',{'crossover'},2)])
def test_operator_isolation_real_search(method,allowed,bootstrap):
    r=run_task(Task('lotka',882),44,method=method,work_limit=50000,attempt_limit=36)
    hist=r.state.history
    assert any(a in allowed for a,status in hist),hist
    seen_evolution=False
    for a,status in hist:
        if a=='restart': assert not seen_evolution
        else:
            seen_evolution=True
            assert a in allowed
    assert all(a in allowed|{'restart'} for a,status in hist)
    # Exactly the necessary number of distinct valid bootstrap trees; duplicates
    # or invalid initial candidates can require extra charged attempts.
    assert sum(a=='restart' and s=='valid' for a,s in hist)>=bootstrap


@pytest.mark.parametrize('method',ARBITRATION_MODES)
def test_equal_caps_and_accounting(method):
    work,attempts=17000,11
    r=run_task(Task('lotka',991),97,method=method,work_limit=work,attempt_limit=attempts)
    assert set(r.counts)==set(COUNTERS)
    assert sum(r.counts.values())==r.actual_work<=work
    assert len(r.state.history)<=r.counts['N_attempt']<=attempts
    assert r.discovery_cost==(r.actual_work if r.success else work)
    assert r.attempt_cost==(r.counts['N_attempt'] if r.success else attempts)
    if method in ('uniform','sobol','prior'): assert all(a=='restart' for a,s in r.state.history)


@pytest.mark.parametrize('method',['uniform','sobol','mutation','crossover','prior'])
def test_new_modes_scale_invariance(method):
    a=run_task(Task('sphere',883),432,method=method,work_limit=26000,attempt_limit=16)
    b=run_task(Task('sphere',883,objective_scale=1e4),432,method=method,work_limit=26000,attempt_limit=16)
    assert a.success==b.success
    assert a.state.history==b.state.history
    assert a.counts==b.counts
    assert a.error==pytest.approx(b.error,rel=1e-8,abs=1e-10)


def test_fixed_low_degree_polynomial_prior_structure():
    from selc.discoverer import polynomial_tree
    for names in (('x',),('x','y'),('g','m','d')):
        rng=np.random.default_rng(558)
        for _ in range(64):
            e=polynomial_tree(names,rng)
            terms=e.args if e.op=='+' else (e,)
            assert 1<=len(terms)<=2
            monomials=[]
            for t in terms:
                assert t.op=='*' and t.args[0].op=='const' and t.args[0].value in GRID
                m=t.args[1]; monomials.append(m)
                assert m.op=='var' or (m.op=='*' and all(a.op=='var' for a in m.args))
                assert all(at(m,p).value in names for p in paths(m) if at(m,p).op=='var')
            assert len(set(monomials))==len(monomials)
            assert check_complexity(e)
