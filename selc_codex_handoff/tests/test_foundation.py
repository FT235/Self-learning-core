"""Independent analytic and seeded fixtures. No full GP/ODE benchmark claim."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from fractions import Fraction
import numpy as np
import pytest
from selc.foundation import (
    normalize_objective, DomainError, Budget, BudgetExceeded, var, const,
    binary, interval, exact_eval, evaluate, canonicalize, check_complexity,
    break_even, Expr,
)
from selc.causal import (
    SCM, paired_rollout, paired_effect, ipw_mean, bounded_ci,
    linear_gaussian_icp, transfer_eligible, robust_policy_gain,
    deployment_policy, propose_policy, verify_policy,
)


@pytest.mark.parametrize("scale",[1e-12,1e-4,1.,1e4,1e12])
def test_scale_invariance(scale):
    x=np.array([0.,1.,4.,9.,16.])
    p=x[:3]
    np.testing.assert_allclose(normalize_objective(scale*x,scale*p),
                               normalize_objective(x,p),rtol=1e-12,atol=1e-12)


def test_affine_invariance():
    x=np.array([-4.,0.,2.,8.])
    np.testing.assert_array_equal(normalize_objective(x,x[:3]),
                                  normalize_objective(8*x+32,8*x[:3]+32))


def test_zero_spread_abstains():
    with pytest.raises(DomainError,match="zero probe spread"):
        normalize_objective([0,1],[0,0])


def test_nonrepresentable_normalization():
    with pytest.raises(DomainError):
        normalize_objective([1e308],[-1e308,1e308])


def test_exact_equivalence_10000_points():
    x=var("x")
    e=binary("+",binary("/",x,x),binary("*",const(1),x))
    d={"x":(1,4)}
    cert=canonicalize(e,d)
    c=cert.expression
    assert cert.trace and canonicalize(c,d).expression==c
    for i in range(10000):
        p={"x":Fraction(10000+3*i,10000)}
        assert exact_eval(e,p)==exact_eval(c,p)
        assert evaluate(e,p)==pytest.approx(cert.evaluate(p),rel=1e-12,abs=1e-12)


def test_domain_guard_before_simplification():
    x=var("x")
    with pytest.raises(DomainError):
        canonicalize(binary("/",x,x),{"x":(-1,1)})
    with pytest.raises(DomainError):
        evaluate(binary("/",x,x),{"x":0})


def test_interval_rational_sign():
    assert interval(binary("/",const(2),var("x")),{"x":(-4,-2)})==(-1,Fraction(-1,2))


def test_no_hidden_clipping():
    assert evaluate(binary("/",const(1),var("x")),{"x":1e-12})==pytest.approx(1e12)


def test_invalid_grammar_and_complexity():
    with pytest.raises(ValueError):
        Expr("sin",(var("x"),))
    e=var("x")
    for _ in range(5):
        e=binary("+",e,const(1))
    assert not check_complexity(e)
    assert e.nodes==11 and e.depth==6


def test_budget_atomic():
    b=Budget(4); b.charge(3)
    with pytest.raises(BudgetExceeded):
        b.charge(2)
    assert b.spent==3
    with pytest.raises(ValueError):
        b.charge(-1)


def test_break_even_strict():
    assert break_even(20000,1000,600)==51
    assert break_even(0,10,9)==1
    assert break_even(20000,1000,1000) is None
    assert 20000+50*600==50*1000


def test_dag_cycle_rejected():
    with pytest.raises(ValueError):
        SCM({"A":["Y"],"Y":["A"]},{"A":lambda p,u:0,"Y":lambda p,u:0})


def confounded_scm():
    return SCM(
        {"C":(),"A":("C",),"Y":("C","A")},
        {"C":lambda p,u:u,
         "A":lambda p,u:int(u < (.9 if p["C"]==0 else .1)),
         "Y":lambda p,u:int(u < (.9-.1*p["A"]-.7*p["C"]))})


def test_confounded_operator_trap_exact():
    # Midpoint quadrature is exact for this finite grid of Bernoulli thresholds.
    scm=confounded_scm()
    obs={0:[],1:[]}; do={0:[],1:[]}
    for c in [0,1]:
        for i in range(10):
            for j in range(10):
                u={"C":c,"A":(i+.5)/10,"Y":(j+.5)/10}
                v=scm.run(u)
                obs[v["A"]].append(v["Y"])
                for a in [0,1]:
                    do[a].append(scm.run(u,{"A":a})["Y"])
    assert np.mean(obs[1])==pytest.approx(.73,abs=1e-12)
    assert np.mean(obs[0])==pytest.approx(.27,abs=1e-12)
    assert np.mean(do[1])==pytest.approx(.45,abs=1e-12)
    assert np.mean(do[0])==pytest.approx(.55,abs=1e-12)


def test_backdoor_adjustment():
    scm=confounded_scm()
    outcomes={(c,a):[] for c in (0,1) for a in (0,1)}
    for c in (0,1):
        for i in range(10):
            for j in range(10):
                u={"C":c,"A":(i+.5)/10,"Y":(j+.5)/10}
                v=scm.run(u)
                outcomes[c,v["A"]].append(v["Y"])
    for a,expected in [(1,.45),(0,.55)]:
        adjusted=sum(.5*np.mean(outcomes[c,a]) for c in (0,1))
        assert adjusted==pytest.approx(expected)


def test_do_mediator_total_and_direct():
    scm=SCM({"A":(),"L":("A",),"Y":("A","L")},
            {"A":lambda p,u:u,"L":lambda p,u:2*p["A"]+u,
             "Y":lambda p,u:p["A"]+3*p["L"]+u})
    noise={"A":0,"L":0,"Y":0}
    assert scm.run(noise,{"A":1})["Y"]-scm.run(noise,{"A":0})["Y"]==7
    assert scm.run(noise,{"A":1,"L":0})["Y"]-scm.run(noise,{"A":0,"L":0})["Y"]==1
    with pytest.raises(ValueError):
        scm.run(noise,{"unknown":1})


def test_do_non_descendant_consistency():
    scm=confounded_scm(); u={"C":1,"A":.5,"Y":.15}
    assert scm.run(u,{"A":0})["C"]==scm.run(u,{"A":1})["C"]==1
    assert scm.run(u,{"A":0})["Y"]!=scm.run(u,{"A":1})["Y"]


def rollout(state,a,rng,budget):
    budget.charge(1)
    state["history"].append(a)
    # Shared mechanism-specific noise; never commit a branch's state.
    return .1*len(state["history"])+.2*a+.1*rng(2,0).random()


def test_paired_clone_and_budget():
    state={"history":[]}; b=Budget(8)
    d,w=paired_rollout(state,1,0,rollout,42,4,b)
    assert d==pytest.approx(.2) and w==(1,1)
    assert state=={"history":[]} and b.spent==8


def test_identical_treatment_and_execution_order():
    state={"history":[]}
    x,_=paired_rollout(state,1,1,rollout,42,4,Budget(8))
    a,_=paired_rollout(state,1,0,rollout,42,4,Budget(8))
    b,_=paired_rollout(state,0,1,rollout,42,4,Budget(8))
    assert x==0 and a==-b


def test_branch_budget_enforced():
    def overrun(state,a,rng,budget):
        budget.charge(2)
        return 0.
    with pytest.raises(BudgetExceeded):
        paired_rollout({},1,0,overrun,1,1,Budget(2))


def test_delayed_benefit():
    def delayed(state,a,rng,budget):
        budget.charge()
        state["gain"]=0. if a==1 else .4
        if budget.limit>=2:
            budget.charge()
            state["gain"]=.8 if a==1 else .4
        return state["gain"]
    a,_=paired_rollout({},1,0,delayed,1,1,Budget(2))
    b,_=paired_rollout({},1,0,delayed,1,2,Budget(4))
    assert a==pytest.approx(-.4) and b==pytest.approx(.4)


def test_ipw_exact_confounded_population():
    # Enumerate weighted frequencies via deterministic repeated units.
    actions=np.array([1]*90+[0]*10+[1]*10+[0]*90)
    y=np.array([1]*72+[0]*18+[1]*9+[0]+[1]+[0]*9+[1]*18+[0]*72)
    p=np.array([.9]*100+[.1]*100)
    assert ipw_mean(actions,y,p,1)==pytest.approx(.45)
    assert ipw_mean(actions,y,1-p,0)==pytest.approx(.55)


def test_positivity_and_invalid_outcomes():
    with pytest.raises(ValueError):
        ipw_mean([0,1],[0,1],[0,1],1)
    with pytest.raises(ValueError):
        paired_effect([2],[0])


def test_conservative_confidence_gate():
    lo,hi=bounded_ci(np.full(10000,.2))
    assert lo>0 and lo<.2<hi
    assert bounded_ci([.2])[0]<0


def test_icp_textbook_example():
    # Code Snippet 7.11: same SCM and environments; independent NumPy RNG.
    rng=np.random.default_rng(1)
    env=np.repeat([0,1],[400,700])
    n=len(env)
    x1=rng.normal(size=n)
    x2=x1+np.where(env==0,.1,1)*rng.normal(size=n)
    y=-.7*x1+.6*x2+.1*rng.normal(size=n)
    x3=np.where(env==0,-2,-1)*y+2.5*x2+.1*rng.normal(size=n)
    parents,accepted,pvals=linear_gaussian_icp(np.column_stack([x1,x2,x3]),y,env)
    assert parents=={0,1}
    assert (0,1) in accepted and pvals[(0,1,2)]<.05


def test_icp_insufficient_data_is_not_evidence():
    X=np.ones((4,1)); y=np.arange(4.); e=[0,0,1,1]
    parents,accepted,pvals=linear_gaussian_icp(X,y,e)
    assert pvals[(0,)] is None
    # Inconclusive p-values may not authorize transfer.
    assert not transfer_eligible([])


def test_invariance_and_negative_transfer():
    assert transfer_eligible([(.20,.22),(.21,.23)])
    assert not transfer_eligible([(.28,.32),(-.32,-.28)])
    assert not transfer_eligible([(.01,.40),(.01,.40)])
    assert not transfer_eligible([(.10,.12),(.20,.22)])


def test_robust_policy_signed_probability_shifts():
    # Moving mass away from a potentially useful action must use its UPPER bound.
    assert robust_policy_gain([.5,.5],[.75,.25],[(.2,.3),(.0,.4)])==pytest.approx(-.05)
    assert robust_policy_gain([.5,.5],[.75,.25],[(.3,.4),(.0,.1)])==pytest.approx(.05)


@pytest.mark.parametrize("flags",[(False,True,True),(True,False,True),(True,True,False),(True,True,True)])
def test_fallback_gate(flags):
    p=deployment_policy([.5,.5],[.8,.2],*flags)
    np.testing.assert_array_equal(p,[.8,.2] if all(flags) else [.5,.5])


def test_policy_proposal_floor_and_abstention():
    p=propose_policy([.5,.5],[.4,0.],[True,False],eta=2)
    assert p[0]>.5 and min(p)>=.05 and p.sum()==pytest.approx(1)
    np.testing.assert_array_equal(propose_policy([.7,.3],[.4,.2],[False,False]),[.7,.3])


def test_causal_credit_scale_invariance():
    v=np.array([0.,1.,2.,3.]); p=v[:2]
    def gains(s):
        q=1/(1+normalize_objective(s*v,s*p))
        return paired_effect(q[:2],q[2:])
    assert gains(1e-12)==pytest.approx(gains(1e12))



def test_certified_rewrite_preserves_domain():
    x=var("x")
    cert=canonicalize(binary("/",x,x),{"x":(1,2)})
    assert cert.expression==const(1)
    assert cert.evaluate({"x":1.5})==1
    with pytest.raises(DomainError,match="outside certified domain"):
        cert.evaluate({"x":0})


def test_underflow_not_silent():
    with pytest.raises(DomainError):
        evaluate(binary("*",var("x"),var("x")),{"x":1e-300})


def test_collider_selection_trap():
    # A and U are independent, neither causally affects the other.
    # Conditioning on survival A or U creates an association.
    scm=SCM({"A":(),"U":(),"V":("A","U"),"Y":("U",)},
            {"A":lambda p,u:u,"U":lambda p,u:u,
             "V":lambda p,u:bool(p["A"] or p["U"]),
             "Y":lambda p,u:p["U"]})
    rows=[scm.run({"A":a,"U":u,"V":0,"Y":0}) for a in (0,1) for u in (0,1)]
    assert np.mean([r["Y"] for r in rows if r["A"]==1])==.5
    assert np.mean([r["Y"] for r in rows if r["A"]==0])==.5
    assert np.mean([r["Y"] for r in rows if r["A"]==0 and r["V"]])==1


def test_policy_level_strict_gate():
    n=10000
    passed,bounds=verify_policy(np.full(n,.2),np.full(n,.15),np.ones(n))
    assert passed and all(lo>0 for lo,hi in bounds)
    # No silent relaxation of strict success non-degradation.
    assert not verify_policy(np.full(n,.2),np.full(n,.15),np.zeros(n))[0]
    assert not verify_policy(np.full(n,.2),np.full(n,-.15),np.ones(n))[0]
