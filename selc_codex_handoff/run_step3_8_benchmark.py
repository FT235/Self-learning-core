"""Frozen diagnostic. No learning, policy proposals, or commits.
Prespecified: 4 tasks/family, 5 profiles, 8-attempt/9000-work short rollouts,
100000/96 full caps, task-cluster stratified percentile bootstrap (10000),
exact two-sided paired sign flips. Negative cost delta is better.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib, json, time
import numpy as np
from scipy.stats import rankdata
from selc.discoverer import (run_task, SearchState, step, rng_factory, UNIFORM,
    prior_restart, uniform_restart, sobol_points, decode_rules, PRIOR_PROFILES)
from selc.meta_evolver import population_quality, BranchLedger
from selc.foundation import Budget, BudgetExceeded
from selc.testbeds import Task, Ledger, prepare

FAMILIES=('logistic','lotka','sphere','rosenbrock')
PROFILES=('P0','P1','P2','Uniform','Sobol')
ARMS=dict(zip(PROFILES[:3],('fixed','sparse_linear','quadratic_pair')))
WORK=100000; ATTEMPTS=96; VERIFY=6000; SHORT_WORK=9000; SHORT_ATTEMPTS=8
MANIFEST_SEED=38003; BOOT_SEED=38004; RESAMPLES=10000; PER_FAMILY=4

def manifest():
    rng=np.random.default_rng(MANIFEST_SEED)
    return tuple((Task(f,int(rng.integers(0,2**32))),int(rng.integers(0,2**32))) for f in FAMILIES for _ in range(PER_FAMILY))

def integrity(root=None):
    root=Path(__file__).resolve().parent if root is None else Path(root)
    hashes=json.loads((root/'step3_7_hashes.json').read_text())
    bad=[n for n,h in hashes.items() if not (root/n).is_file() or hashlib.sha256((root/n).read_bytes()).hexdigest()!=h]
    if bad: raise AssertionError(f'legacy files changed: {bad}')
    return len(hashes)

def full_settings(profile):
    if profile in ARMS: return dict(method='prior',prior_profile=ARMS[profile])
    if profile=='Uniform': return dict(method='uniform')
    if profile=='Sobol': return dict(method='sobol')
    raise ValueError('unknown profile')

def short_sampler(task,seed,profile):
    if profile in ARMS: return prior_restart(ARMS[profile])
    if profile=='Uniform': return uniform_restart
    if profile=='Sobol':
        # Same full-run block, not a new sequence or a different seed.
        points=sobol_points(seed,task.outputs,ATTEMPTS)
        return lambda t,r,k: decode_rules(t,points[k])
    raise ValueError('unknown profile')

def short_run(data,seed,profile):
    """Exact Step 3.7 horizon, including continuation after selection success.
    Empty state for each fixed arm; no held-out data, policy or meta state.
    Reusing the identical deterministic reference branch across contrasts
    avoids redundant computation. Its dependence is retained in inference.
    """
    state=SearchState(); ledger=BranchLedger(Budget(SHORT_WORK),SHORT_ATTEMPTS)
    sampler=short_sampler(data.task,seed,profile)
    try:
        while ledger.counts['N_attempt']<SHORT_ATTEMPTS:
            step(state,data,UNIFORM,rng_factory(seed),ledger,forced='restart',restart_sampler=sampler)
    except BudgetExceeded: pass
    q=population_quality(state,data.task.threshold)
    assert 0<=q<=1 and ledger.spent==ledger.budget.spent<=SHORT_WORK
    assert ledger.counts['N_attempt']<=SHORT_ATTEMPTS
    return q,dict(ledger.counts),tuple(state.history)

@dataclass(frozen=True)
class Row:
    family: str
    task_seed: int
    search_seed: int
    profile: str
    quality: float
    short_counts: dict
    short_history: tuple
    success: bool
    cost: int
    attempts: int
    actual: int
    counts: dict
    error: float
    heldout: float

def evaluate_task(task,seed):
    prep=Ledger(80000-2*SHORT_WORK,{'N_attempt':0}); data=prepare(task,prep)
    # Complete all short rollouts before any full-run held-out verification.
    shorts={p:short_run(data,seed,p) for p in PROFILES}; rows=[]
    for p in PROFILES:
        q,c,h=shorts[p]
        r=run_task(task,seed,**full_settings(p),work_limit=WORK,attempt_limit=ATTEMPTS,verify_reserve=VERIFY)
        assert r.actual_work==sum(r.counts.values())<=WORK and r.counts['N_attempt']<=ATTEMPTS
        assert r.discovery_cost==(r.actual_work if r.success else WORK)
        rows.append(Row(task.family,task.seed,seed,p,q,c,h,r.success,r.discovery_cost,r.attempt_cost,r.actual_work,r.counts,r.error,r.heldout_error))
    return rows,prep.spent

def aligned(rows):
    """Validate full task/profile keys before forming aligned matrices."""
    if not rows: raise ValueError('empty rows')
    groups={}
    for r in rows:
        k=(r.family,r.task_seed,r.search_seed)
        g=groups.setdefault(k,{})
        if r.profile not in PROFILES or r.profile in g: raise ValueError('duplicate/unknown profile')
        g[r.profile]=r
    if any(set(g)!=set(PROFILES) for g in groups.values()): raise ValueError('incomplete matched task')
    if len({(f,t) for f,t,s in groups})!=len(groups): raise ValueError('search seed mismatch or repeated task')
    keys=tuple(groups)
    return keys, np.array([[groups[k][p].quality for p in PROFILES] for k in keys]), np.array([[groups[k][p].cost for p in PROFILES] for k in keys]), np.array([[groups[k][p].success for p in PROFILES] for k in keys],bool)

def spearman(x,y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    if x.shape!=y.shape or x.size<2 or not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError('invalid aligned observations')
    a=rankdata(x.ravel()); b=rankdata(y.ravel()); a-=a.mean(); b-=b.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(a@b/den,-1,1)) if den else float('nan')

def bootstrap_indices(groups,seed=BOOT_SEED,resamples=RESAMPLES):
    groups=np.asarray(groups); rng=np.random.default_rng(seed)
    if groups.ndim!=1 or not groups.size or resamples<1: raise ValueError('invalid bootstrap groups')
    return np.concatenate([rng.choice(ix,(resamples,len(ix)),replace=True) for g in dict.fromkeys(groups) for ix in [np.flatnonzero(groups==g)]],axis=1)

def rho_bootstrap(short,terminal,groups,seed=BOOT_SEED,resamples=RESAMPLES):
    """Resample entire task rows (four dependent contrasts), stratify family.
    Re-rank for every resample, retaining average ranks for ties. Undefined
    constant-vector resamples are counted and excluded, not replaced by zero.
    """
    x=np.asarray(short,float); y=np.asarray(terminal,float)
    if x.ndim!=2 or x.shape!=y.shape or len(groups)!=len(x): raise ValueError('unaligned contrasts')
    r=spearman(x,y); idx=bootstrap_indices(groups,seed,resamples); out=[]
    for batch in np.array_split(idx,max(1,(resamples+499)//500)):
        a=rankdata(x[batch].reshape(len(batch),-1),axis=1); b=rankdata(y[batch].reshape(len(batch),-1),axis=1)
        a-=a.mean(axis=1,keepdims=True); b-=b.mean(axis=1,keepdims=True)
        den=np.sqrt(np.sum(a*a,axis=1)*np.sum(b*b,axis=1)); mask=den>0
        out.extend(np.clip(np.sum(a[mask]*b[mask],axis=1)/den[mask],-1,1))
    ci=tuple(map(float,np.quantile(out,[.025,.975]))) if out and np.isfinite(r) else (float('nan'),float('nan'))
    return r,ci,len(out)

def delta_bootstrap(d,groups,seed=BOOT_SEED,resamples=RESAMPLES):
    d=np.asarray(d,float)
    if d.ndim!=1 or len(d)!=len(groups) or not np.isfinite(d).all(): raise ValueError('unaligned differences')
    return tuple(map(float,np.quantile(d[bootstrap_indices(groups,seed,resamples)].mean(axis=1),[.025,.975])))

def permutation_p(d):
    """Exact paired two-sided sign-flip test of |sum(delta)|.
    Requires exchangeability within pairs under the sharp null (or symmetric
    independent task differences); no Gaussian assumption. Zero differences
    can be dropped because they multiply every sign pattern equally.
    """
    d=np.asarray(d,float)
    if d.ndim!=1 or not d.size or not np.isfinite(d).all(): raise ValueError('invalid differences')
    obs=abs(d.sum()); d=d[d!=0]; n=len(d)
    if n>20: raise ValueError('exact enumeration limited to 20 nonzero pairs')
    vals=np.array([0.])
    for v in d: vals=np.concatenate((vals+v,vals-v))
    return float(np.mean(np.abs(vals)>=obs-1e-12*max(1,np.abs(d).sum())))

def holm(pvalues):
    p=np.asarray(pvalues,float); order=np.argsort(p); out=np.empty_like(p)
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out

def gate_a(r):
    return 'UNDEFINED / NOT PASSED' if not np.isfinite(r) else 'PASS' if r>=.60 else 'WEAK' if r>=.40 else 'FAIL'

def main():
    start=time.perf_counter(); print('SELC Step 3.8 | frozen diagnostic | no policy updates authorized',flush=True)
    print('legacy files byte-identical:',integrity()); tasks=manifest(); rows=[]; prep_work=0
    print(f'manifest seed={MANIFEST_SEED}; tasks={len(tasks)}; profiles={PROFILES}; full cap={WORK}/{ATTEMPTS}; verify reserve={VERIFY}; short cap={SHORT_WORK}/{SHORT_ATTEMPTS}; bootstrap={RESAMPLES} seed={BOOT_SEED}')
    print('Fixed profiles:',json.dumps({p:PRIOR_PROFILES[a].weights for p,a in ARMS.items()}))
    print('Manifest:',json.dumps([(t.family,t.seed,s) for t,s in tasks]))
    print('Short: identical Step 3.7 fit/select horizon, no early success stop; matched full runs stop at first selection success with one final verification. Short branches separately charged; no commits, no learner. Reference short reused once per task.')
    for t,s in tasks:
        rr,w=evaluate_task(t,s); rows.extend(rr); prep_work+=w
        for r in rr: print('ROW',json.dumps(r.__dict__,allow_nan=True))
        print('completed',t.family,t.seed,'elapsed',round(time.perf_counter()-start,3),flush=True)
    keys,q,c,s=aligned(rows); families=np.array([k[0] for k in keys]); x=q[:,1:]-q[:,:1]; y=(c[:,:1]-c[:,1:])/WORK
    for i,k in enumerate(keys):
        for j,p in enumerate(PROFILES[1:]): print('CONTRAST',*k,p,'short=',repr(x[i,j]),'terminal=',repr(y[i,j]))
    scopes=[('Overall',np.ones(len(keys),bool))]+[(f,families==f) for f in FAMILIES]
    print('EXPERIMENT A | scope tasks contrasts rho CI_low CI_high defined_bootstrap')
    for label,mask in scopes:
        r,ci,n=rho_bootstrap(x[mask],y[mask],families[mask]); print(f'A {label} {sum(mask)} {x[mask].size} {r:.9f} {ci[0]:.9f} {ci[1]:.9f} {n}/{RESAMPLES}')
        if label=='Overall': print('Gate A:',gate_a(r))
    print('EXPERIMENT B | scope rank profile successes/n success_rate mean_capped_work delta_vs_P0 CI_low CI_high exact_p')
    winners={}; checks=[]
    for label,mask in scopes:
        costs=c[mask]; successes=s[mask]; g=families[mask]; means=costs.mean(axis=0); rates=successes.mean(axis=0)
        order=sorted(range(len(PROFILES)),key=lambda j:(means[j],-rates[j],j))
        if label!='Overall': winners[label]=[PROFILES[j] for j in order if (means[j],rates[j])==(means[order[0]],rates[order[0]])]
        for rank,j in enumerate(order,1):
            d=costs[:,j]-costs[:,0]; ci=delta_bootstrap(d,g); p=permutation_p(d)
            print(f'B {label} {rank} {PROFILES[j]} {successes[:,j].sum()}/{len(g)} {rates[j]:.4f} {means[j]:.4f} {d.mean():+.4f} {ci[0]:+.4f} {ci[1]:+.4f} {p:.9f}')
        print('Success-rate order',label,','.join(PROFILES[j] for j in sorted(range(len(PROFILES)),key=lambda j:(-rates[j],means[j],j))))
        for j in range(3):
            d=costs[:,j]-costs[:,3]; checks.append((label,PROFILES[j],float(d.mean()),delta_bootstrap(d,g),permutation_p(d),bool(rates[j]>=rates[3])))
    adjusted=holm([v[4] for v in checks]); print('STRUCTURAL PRIORS vs Uniform | scope profile delta CI_low CI_high exact_p Holm_p success_not_lower reliable_diagnostic')
    reliable=[]
    for (label,p,d,ci,pv,ok),adj in zip(checks,adjusted):
        passed=bool(d<0 and ci[1]<0 and adj<.05 and ok); reliable.append(passed)
        print(f'U {label} {p} {d:+.4f} {ci[0]:+.4f} {ci[1]:+.4f} {pv:.9f} {adj:.9f} {ok} {passed}')
    distinct=len({v[0] for v in winners.values() if len(v)==1})>=2
    print('Gate B distinct unique best profiles across >=2 families:',distinct,'winners:',json.dumps(winners))
    print('Gate B any prior reliably beats Uniform (diagnostic Holm across 15 comparisons, upper CI<0, success not lower):',any(reliable))
    print('Short actual branch work:',sum(sum(r.short_counts.values()) for r in rows),'short reserved branch caps:',len(rows)*SHORT_WORK,'shared preparation:',prep_work,'full actual:',sum(r.actual for r in rows))
    print('Layer 3 freeze: no meta-evolver instantiated, no proposals/commits, no gate invoked. Rosenbrock evaluation is diagnostic, not training. No learned deployment policy or break-even claim.')
    print('Bootstrap is task-cluster stratified, percentile diagnostic; permutation tests assume exchangeability/symmetry under null, unadjusted versus P0; Holm diagnostic vs Uniform. Four tasks per family; rankings descriptive, no reliable feature-based selector established.')
    print(f'elapsed_seconds={time.perf_counter()-start:.3f}')

if __name__=='__main__': main()
