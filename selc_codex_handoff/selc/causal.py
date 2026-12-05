"""SELC Step 3.1: executable causal foundations, not a full Discoverer.

SCM surgery (Peters et al. ch. 6), randomized paired interventions, known
propensity adjustment, and linear-Gaussian ICP (ch. 7). Confidence and transfer
gates are SELC-specific. No claim of arbitrary OOD transfer.
"""
from dataclasses import dataclass
from copy import deepcopy
from itertools import combinations
import math
import numpy as np
from scipy import stats
from .foundation import Budget


class SCM:
    """Each equation receives its declared parent dict and exogenous input."""
    def __init__(self, parents, mechanisms):
        self.parents = {k: tuple(v) for k,v in parents.items()}
        self.mechanisms = dict(mechanisms)
        if set(self.parents)!=set(self.mechanisms):
            raise ValueError("every variable requires one mechanism")
        order=[]
        while len(order)<len(self.parents):
            ready=[k for k,p in self.parents.items() if k not in order and set(p)<=set(order)]
            if not ready:
                raise ValueError("cycle or unknown parent")
            order.extend(ready)
        self.order=tuple(order)

    def run(self, noise, do=None):
        do = {} if do is None else dict(do)
        if set(do)-set(self.order):
            raise ValueError("unknown intervention")
        values={}
        for k in self.order:
            values[k] = do[k] if k in do else self.mechanisms[k](
                {j:values[j] for j in self.parents[k]},noise[k])
        return values


def paired_rollout(snapshot, action, reference, rollout, seed, horizon, total_budget):
    """rollout(state, forced_action, rng_factory, branch_budget) -> gain in [0,1].
    Callback must charge work BEFORE performing it. No winner is committed.
    Charge the outer ledger up front for both reserved branch budgets; unused
    reservations remain charged (conservative). Exceptions propagate.
    """
    if type(horizon) is not int or horizon<=0:
        raise ValueError("positive integral horizon required")
    total_budget.charge(2*horizon)
    def branch(a):
        # Stable mechanism/step keys avoid RNG stream desynchronization.
        def rng(mechanism, step=0):
            return np.random.default_rng(np.random.SeedSequence([seed,mechanism,step]))
        b=Budget(horizon)
        y=float(rollout(deepcopy(snapshot),a,rng,b))
        if not np.isfinite(y) or not 0<=y<=1:
            raise ValueError("gain must be finite and in [0,1]")
        return y,b.spent
    ya,wa=branch(action)
    yr,wr=branch(reference)
    return ya-yr, (wa,wr)


def paired_effect(treatment, reference):
    a,b=np.asarray(treatment,float),np.asarray(reference,float)
    if a.ndim!=1 or a.shape!=b.shape or a.size==0 or not np.isfinite(a).all() or not np.isfinite(b).all() or np.any((a<0)|(a>1)|(b<0)|(b>1)):
        raise ValueError("paired gains must be nonempty aligned vectors in [0,1]")
    return float(np.mean(a-b))


def ipw_mean(actions, outcomes, propensities, target):
    """Propensities are P(A=target | pre-action state) for EVERY unit.
    Requires known randomized assignment, positivity and correct target sample.
    """
    a,y,p=np.asarray(actions),np.asarray(outcomes,float),np.asarray(propensities,float)
    if a.ndim!=1 or a.size==0 or a.shape!=y.shape or a.shape!=p.shape:
        raise ValueError("aligned nonempty vectors required")
    if not np.isfinite(y).all() or not np.isfinite(p).all() or np.any((p<=0)|(p>1)) or np.any((y<0)|(y>1)):
        raise ValueError("invalid outcome or positivity violation")
    return float(np.mean((a==target)*y/p))


def bounded_ci(differences, alpha=.05):
    """Two-sided Hoeffding interval for independent task-level contrasts in [-1,1]."""
    d=np.asarray(differences,float)
    if d.ndim!=1 or d.size==0 or not np.isfinite(d).all() or np.any(abs(d)>1) or not 0<alpha<1:
        raise ValueError("invalid contrasts or alpha")
    m=float(d.mean())
    radius=math.sqrt(2*math.log(2/alpha)/d.size)
    return max(-1.,m-radius), min(1.,m+radius)


def linear_gaussian_icp(X,y,env,alpha=.05,max_predictors=7):
    """Exhaustive linear Gaussian ICP using a common-vs-separate regression
    F test plus pairwise residual variance F tests (Bonferroni within subset).
    Requires iid units, correct Gaussian linear conditional, independent errors,
    full-rank designs and adequate observations in each environment.
    Untestable subsets are retained as inconclusive to avoid overclaiming.
    Returns (intersection, accepted_subsets, subset_pvalues); None p = untestable.
    Non-rejection is NOT a transfer certificate.
    """
    X,y,env=np.asarray(X,float),np.asarray(y,float),np.asarray(env)
    if X.ndim!=2 or y.shape!=(len(X),) or env.shape!=y.shape or not np.isfinite(X).all() or not np.isfinite(y).all() or not 0<alpha<1 or X.shape[1]>max_predictors:
        raise ValueError("invalid ICP inputs")
    groups=[np.flatnonzero(env==e) for e in np.unique(env)]
    if len(groups)<2:
        raise ValueError("need multiple environments")
    accepted=[]; pvals={}
    def fit(D,v):
        if len(v)<=D.shape[1] or np.linalg.matrix_rank(D)!=D.shape[1]:
            return None
        beta=np.linalg.lstsq(D,v,rcond=None)[0]
        res=v-D@beta
        return float(res@res), len(v)-D.shape[1]
    for size in range(X.shape[1]+1):
        for subset in combinations(range(X.shape[1]),size):
            D=np.column_stack((np.ones(len(X)),X[:,subset]))
            pool=fit(D,y)
            separate=[fit(D[g],y[g]) for g in groups]
            if pool is None or any(s is None or s[0]<=0 for s in separate):
                pvals[subset]=None; accepted.append(subset); continue
            rss=sum(s[0] for s in separate); df=sum(s[1] for s in separate)
            q=(len(groups)-1)*D.shape[1]
            F=max(0.,(pool[0]-rss)/q)/(rss/df)
            ps=[stats.f.sf(F,q,df)]
            for (s1,d1),(s2,d2) in combinations(separate,2):
                ratio=(s1/d1)/(s2/d2)
                ps.append(min(1.,2*min(stats.f.cdf(ratio,d1,d2),stats.f.sf(ratio,d1,d2))))
            p=float(min(1.,len(ps)*min(ps)))
            pvals[subset]=p
            if p>=alpha:
                accepted.append(subset)
    parents=set.intersection(*(set(s) for s in accepted)) if accepted else set()
    return parents,tuple(accepted),pvals


def transfer_eligible(intervals, min_gain=.02, tolerance=.05):
    """Simultaneous effect intervals across prespecified environments.
    Certify practical mean-effect equivalence only; all support/SCM assumptions
    must be established separately. Conservative difference via interval bounds.
    """
    if len(intervals)<2 or not 0<=min_gain<1 or not 0<=tolerance<=2:
        return False
    for lo,hi in intervals:
        if not (-1<=lo<=hi<=1) or lo<=min_gain:
            return False
    return max(hi for lo,hi in intervals)-min(lo for lo,hi in intervals)<=tolerance


def robust_policy_gain(old,new,intervals):
    """Worst-case single-decision gain over simultaneous action-effect intervals
    relative to a common reference. Signed shifts require both interval ends."""
    old,new,bounds=np.asarray(old,float),np.asarray(new,float),np.asarray(intervals,float)
    if old.ndim!=1 or old.size==0 or new.shape!=old.shape or bounds.shape!=(len(old),2) or not np.isfinite(old).all() or not np.isfinite(new).all() or not np.isfinite(bounds).all() or np.any(old<0) or np.any(new<0) or not np.isclose(old.sum(),1,rtol=0,atol=1e-12) or not np.isclose(new.sum(),1,rtol=0,atol=1e-12) or np.any(bounds[:,0]>bounds[:,1]) or np.any(abs(bounds)>1):
        raise ValueError("invalid policy/effect intervals")
    d=new-old
    return float(np.dot(d,np.where(d>=0,bounds[:,0],bounds[:,1])))


def deployment_policy(baseline, proposed, supported, invariant, policy_verified):
    """Fail-closed binary gate; inputs refer to independent, prespecified evidence."""
    base,p=np.asarray(baseline,float),np.asarray(proposed,float)
    robust_policy_gain(base,p,np.zeros((len(base),2)))
    return (p if supported and invariant and policy_verified else base).copy()


def propose_policy(current, scores, eligible, eta=.1, exploration=.1):
    """Exponentially tilt probabilities; return proposal, not acceptance.
    With no eligible evidence, do not change the policy. All actions here legal.
    """
    p,s,ok=np.asarray(current,float),np.asarray(scores,float),np.asarray(eligible)
    if p.ndim!=1 or not p.size or p.shape!=s.shape or p.shape!=ok.shape or ok.dtype.kind!="b" or not np.isfinite(p).all() or not np.isfinite(s).all() or np.any(p<=0) or not np.isclose(p.sum(),1,rtol=0,atol=1e-12) or not np.isfinite(eta) or eta<0 or not 0<exploration<1:
        raise ValueError("invalid probability proposal")
    if np.any(p < exploration/len(p)-1e-12):
        raise ValueError("current policy violates exploration floor")
    if not ok.any():
        return p.copy()
    logits=np.log(p)+eta*np.where(ok,s,0)
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite proposal")
    q=np.exp(logits-logits.max())
    return (1-exploration)*q/q.sum()+exploration/len(p)


def verify_policy(eval_differences, work_differences, success_differences,
                  alpha=.05, min_gain=0.):
    """Strict Phase 1 gate: independent paired task-level differences, with
    positive meaning benefit. Caller supplies normalized capped cost
    contrasts and paired success indicators. Bonferroni across 3 metrics;
    caller allocates alpha across strata and update attempts.
    """
    if not 0<alpha<1 or not 0<=min_gain<1:
        raise ValueError("invalid gate settings")
    ds=[np.asarray(d,float) for d in (eval_differences,work_differences,success_differences)]
    if len({x.shape for x in ds})!=1 or not np.isin(ds[2],[-1,0,1]).all():
        raise ValueError("aligned task contrasts and binary success differences required")
    bounds=[bounded_ci(d,alpha/3) for d in ds]
    return (bounds[0][0]>min_gain and bounds[1][0]>min_gain and bounds[2][0]>=0), bounds


# Step 3.5: additive finite-sample interval, legacy Hoeffding untouched.
def empirical_bernstein_radius(differences, alpha=.05):
    """Two-sided Maurer & Pontil (2009), Theorem 4, for iid [-1,1] draws.
    Apply one-sided bound to D and -D at alpha/2, with range R=2 and
    unbiased sample variance (ddof=1). No estimated-range substitution.
    n<2 has no usable variance estimate: return infinity (abstention).
    """
    d=np.asarray(differences,float)
    if d.ndim!=1 or not np.isfinite(d).all() or np.any(np.abs(d)>1) or not 0<alpha<1:
        raise ValueError('invalid contrasts or alpha')
    n=d.size
    if n<2: return math.inf
    log=math.log(4.)-math.log(alpha)
    return math.sqrt(2*float(np.var(d,ddof=1))*log/n)+14*log/(3*(n-1))


def empirical_bernstein_ci(differences, alpha=.05):
    """Bounded two-sided confidence interval; n<2 returns full support."""
    r=empirical_bernstein_radius(differences,alpha)
    if math.isinf(r): return -1.,1.
    m=float(np.mean(differences))
    return max(-1.,m-r),min(1.,m+r)
