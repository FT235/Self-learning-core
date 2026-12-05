"""Frozen multi-horizon audit; no learning or policy updates.
Prespecified 39003 manifest, 39004 bootstrap seed, 16 tasks, 5 fixed profiles.
Capture the legacy first selection pass and cost, continue fit/select only to
96 attempts or search work cap, then verify the captured rule once. No test
feedback. A coefficient trial is charged but is not an independently selected
candidate: attempt-boundary snapshots expose only completed selections.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib, json, math, time
import numpy as np
from scipy.stats import rankdata
from run_step3_8_benchmark import (FAMILIES, PROFILES, WORK, ATTEMPTS, VERIFY,
    full_settings, short_sampler, bootstrap_indices, permutation_p)
from selc.discoverer import SearchState, step, rng_factory, UNIFORM
from selc.testbeds import Task, Ledger, prepare, residual
from selc.discoverer import error
from selc.foundation import BudgetExceeded, DomainError
from selc.meta_evolver import population_quality
from selc.causal import empirical_bernstein_ci, empirical_bernstein_radius

HORIZONS=(8,24,48); REWARDS=('R0','TWED','RPDR'); EPS=1e-10
MANIFEST_SEED=39003; BOOT_SEED=39004; RESAMPLES=10000

def integrity(root=None):
    root=Path(__file__).resolve().parent if root is None else Path(root)
    hashes=json.loads((root/'step3_8_hashes.json').read_text())
    for n,h in hashes.items():
        assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h, n
    return len(hashes)

def manifest():
    rng=np.random.default_rng(MANIFEST_SEED)
    return tuple((Task(f,int(rng.integers(0,2**32))),int(rng.integers(0,2**32))) for f in FAMILIES for _ in range(4))

class TraceLedger(Ledger):
    def __init__(self,state,threshold):
        super().__init__(WORK-VERIFY,{'N_attempt':ATTEMPTS}); self.state=state; self.threshold=threshold; self.trace={}
    def snapshot(self):
        k=self.counts['N_attempt']
        if k:
            self.trace[k]=(math.inf if self.state.best is None else self.state.best.error,
                           population_quality(self.state,self.threshold),self.spent)
    def charge(self,key,n=1):
        if key=='N_attempt': self.snapshot()
        super().charge(key,n)

@dataclass(frozen=True)
class TraceRow:
    family:str; task_seed:int; search_seed:int; profile:str
    errors:tuple; qualities:tuple; work_trace:tuple; observed_attempts:int
    success:bool; cost:int; terminal_counts:dict; terminal_actual:int
    terminal_error:float; heldout_error:float; trace_counts:dict; total_actual:int


def trajectory(task,seed,profile):
    full_settings(profile) # validate fixed profile
    state=SearchState(); search=TraceLedger(state,task.threshold)
    sampler=short_sampler(task,seed,profile); rng=rng_factory(seed)
    first=None; first_counts=None
    try:
        data=prepare(task,search)
        while search.counts['N_attempt']<ATTEMPTS:
            step(state,data,UNIFORM,rng,search,forced='restart',restart_sampler=sampler)
            search.snapshot()
            if first is None and state.best is not None and state.best.error<=task.threshold:
                first=state.best; first_counts=dict(search.counts)
    except (BudgetExceeded,DomainError): pass
    search.snapshot()
    if first_counts is None: first_counts=dict(search.counts)
    verify=Ledger(VERIFY,{'N_attempt':0}); test_error=math.inf; success=False
    # Only the captured first-passing candidate is verified, after ALL trace measurements.
    if first is not None:
        try:
            test_error=error(task,residual(data,first.rules,'test',verify)); success=test_error<=task.threshold
        except (BudgetExceeded,DomainError): pass
    n=search.counts['N_attempt']; assert set(search.trace)==set(range(1,n+1))
    last=search.trace.get(n,(math.inf,0.,search.spent)); vals=[search.trace.get(k,last) for k in range(1,ATTEMPTS+1)]
    ec,qc,wc=map(tuple,zip(*vals)); tc={k:v+verify.counts[k] for k,v in first_counts.items()}
    actual=sum(tc.values()); total=search.spent+verify.spent
    assert actual<=total<=WORK and n<=ATTEMPTS
    return TraceRow(task.family,task.seed,seed,profile,ec,qc,wc,n,bool(success),actual if success else WORK,tc,actual,
                    first.error if first is not None else last[0],test_error,dict(search.counts),total)


def normalized_errors(errors,threshold):
    e=np.asarray(errors,float)
    if e.ndim!=1 or not len(e) or np.isnan(e).any() or np.any(e<0) or not np.isfinite(threshold) or threshold<=0: raise ValueError('invalid error trajectory or scale')
    return e/threshold

def log_fraction(a,b):
    # a,b dimensionless. Missing baseline means no measured progress.
    if not np.isfinite(a) or not np.isfinite(b) or a<=0: return 0.
    den=np.log(a+EPS)-np.log(EPS)
    return float(np.clip((np.log(a+EPS)-np.log(b+EPS))/den,-1,1)) if den>0 else 0.

def twed(errors,threshold):
    e=normalized_errors(errors,threshold); ix=np.flatnonzero(np.isfinite(e))
    if not len(ix): return 0.
    # No candidate at t=0: first finite observed selection error is e0.
    # Before it, reward is 0. Never use an error outside the requested prefix.
    base=e[ix[0]]; weights=np.arange(len(e),0,-1,dtype=float)
    gains=np.array([log_fraction(base,b) if i>=ix[0] else 0. for i,b in enumerate(e)])
    return float(np.clip(weights@gains/weights.sum(),-1,1))

def rpdr(errors,threshold):
    e=normalized_errors(errors,threshold)
    if len(e)<2: return 0.
    return log_fraction(e[len(e)//2-1],e[-1])

def rewards(row,threshold):
    return np.array([[row.qualities[h-1],twed(row.errors[:h],threshold),rpdr(row.errors[:h],threshold)] for h in HORIZONS])

def aligned(rows):
    groups={}
    for r in rows:
        k=(r.family,r.task_seed,r.search_seed); g=groups.setdefault(k,{})
        if r.profile not in PROFILES or r.profile in g: raise ValueError('duplicate or unknown profile')
        g[r.profile]=r
    if not groups or any(set(g)!=set(PROFILES) for g in groups.values()) or len({k[:2] for k in groups})!=len(groups): raise ValueError('incomplete matched tasks')
    keys=tuple(groups); ordered=[[groups[k][p] for p in PROFILES] for k in keys]
    q=np.array([[rewards(r,Task(r.family,r.task_seed).threshold) for r in rr] for rr in ordered])
    c=np.array([[r.cost for r in rr] for rr in ordered]); s=np.array([[r.success for r in rr] for rr in ordered],bool)
    return keys,q[:,1:]-q[:,:1],(c[:,:1]-c[:,1:])/WORK,c,s


def pair_matrices(x,y):
    # Exact tie handling. Every within-task and between-task contrast pair is
    # weighted by task multiplicity. Self comparisons have zero contribution.
    x=np.asarray(x,float); y=np.asarray(y,float)
    if x.ndim!=2 or x.shape!=y.shape or not x.size or not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError('invalid contrasts')
    n,k=x.shape; a=x.ravel(); b=y.ravel(); sx=np.sign(a[:,None]-a); sy=np.sign(b[:,None]-b)
    return [z.reshape(n,k,n,k).sum(axis=(1,3)) for z in (sx*sy,np.abs(sx),np.abs(sy))]

def tau_values(x,y,weights):
    m=pair_matrices(x,y); w=np.asarray(weights,float)
    v=[np.sum((w@a)*w,axis=1) for a in m]; den=np.sqrt(v[1]*v[2]); out=np.full(len(w),np.nan)
    np.divide(v[0],den,out=out,where=den>0); return np.clip(out,-1,1)

def kendall_tau_b(x,y):
    a=np.asarray(x,float).reshape(1,-1); b=np.asarray(y,float).reshape(1,-1)
    return float(tau_values(a,b,[[1]])[0])

def weighted_spearman(x,y,weights):
    # Weighted average ranks equal reranking the expanded bootstrap sample.
    n,k=x.shape; a=x.ravel(); b=y.ravel(); w=np.repeat(weights,k,axis=1)
    ranks=[]
    for v in (a,b):
        cmp=(v[:,None]>v[None,:]).astype(float)+.5*(v[:,None]==v[None,:])
        rank=w@cmp.T; rank-=np.sum(rank*w,axis=1,keepdims=True)/w.sum(axis=1,keepdims=True)
        ranks.append(rank)
    a,b=ranks; den=np.sqrt(np.sum(w*a*a,axis=1)*np.sum(w*b*b,axis=1)); out=np.full(len(w),np.nan)
    np.divide(np.sum(w*a*b,axis=1),den,out=out,where=den>0); return np.clip(out,-1,1)

def correlation_bootstrap(x,y,groups,resamples=RESAMPLES,seed=BOOT_SEED):
    x=np.asarray(x,float); y=np.asarray(y,float)
    if x.ndim!=2 or x.shape!=y.shape or len(groups)!=len(x) or not len(x): raise ValueError('invalid aligned clusters')
    idx=bootstrap_indices(groups,seed,resamples); n=len(x)
    w=np.zeros((resamples,n),dtype=int); np.add.at(w,(np.arange(resamples)[:,None],idx),1)
    unique,inverse=np.unique(w,axis=0,return_inverse=True); w=np.vstack((np.ones(n),unique))
    out=[]
    for v in (tau_values(x,y,w),weighted_spearman(x,y,w)):
        z=v[1:][inverse]; good=z[np.isfinite(z)]; ci=np.quantile(good,[.025,.975]) if len(good) and np.isfinite(v[0]) else [np.nan,np.nan]
        out.append((float(v[0]),float(ci[0]),float(ci[1]),len(good)))
    return tuple(out)

def qualifies(stat):
    p,lo,hi,n=stat
    return bool(np.isfinite([p,lo,hi]).all() and (lo>=.40 or (p>=.60 and lo>0)))

def gate_a2(stats):
    # Conservative interpretation: require same metric and both all/solvable
    # views for two families, and identifiable nonnegative Lotka in both views.
    for metric in range(2):
        lotka=[stats.get((v,'lotka')) for v in ('all','solvable')]
        if any(z is None or not np.isfinite(z[metric][0]) or z[metric][0]<0 for z in lotka): continue
        count=sum(all(stats.get((v,f)) is not None and qualifies(stats[v,f][metric]) for v in ('all','solvable')) for f in FAMILIES)
        if count>=2: return True
    return False

def positive_control(d,alpha=.05):
    d=np.asarray(d,float); return (float(d.mean()),empirical_bernstein_radius(d,alpha),empirical_bernstein_ci(d,alpha),permutation_p(d))

def main():
    start=time.perf_counter(); print('SELC Step 3.9 | frozen terminal-alignment diagnostic',flush=True)
    print('legacy files byte-identical:',integrity()); tasks=manifest(); print('manifest:',json.dumps([(t.family,t.seed,s) for t,s in tasks])); print('caps:',WORK,ATTEMPTS,VERIFY,'bootstrap:',RESAMPLES,BOOT_SEED)
    print('First selection pass frozen; continued search uses fit/select only; final verification once on captured candidate. Missing attempts carry forward; Q3 measured on full-budget prefix, not separate 9000-work short rollout. e0=first finite selection error within prefix; errors divided by task threshold; epsilon=1e-10. Gate A2 same metric on both views, identifiable Lotka nonnegative.')
    rows=[]
    for t,s in tasks:
        for p in PROFILES: rows.append(trajectory(t,s,p))
        print('completed',t.family,t.seed,round(time.perf_counter()-start,3),flush=True)
    # Complete trace log separate from human-readable statistics. Nonfinite errors serialized as null.
    def clean(v):
        if isinstance(v,float) and not math.isfinite(v): return None
        if isinstance(v,(tuple,list)): return [clean(x) for x in v]
        if isinstance(v,dict): return {k:clean(x) for k,x in v.items()}
        return v
    with open('logs/step3_9_trajectories.jsonl','w') as f:
        for r in rows: f.write(json.dumps(clean(r.__dict__),allow_nan=False)+'\n')
    keys,x,y,c,s=aligned(rows); fam=np.array([k[0] for k in keys]); solvable=s.any(axis=1)
    print('PROFILE success mean_capped_work terminal_actual trace_actual')
    for j,p in enumerate(PROFILES): print('P',p,f'{s[:,j].sum()}/16',f'{c[:,j].mean():.4f}',sum(r.terminal_actual for r in rows if r.profile==p),sum(r.total_actual for r in rows if r.profile==p))
    for f in FAMILIES: print('F',f,'successes',s[fam==f].sum(axis=0).tolist(),'solvable',sum(solvable&(fam==f)))
    print('CORRELATIONS: H reward view family n tau lo hi defined rho lo hi defined')
    gates=[]
    for i,h in enumerate(HORIZONS):
        for j,r in enumerate(REWARDS):
            stats={}
            for view,base in [('all',np.ones(len(fam),bool)),('solvable',solvable)]:
                for f in ('overall',*FAMILIES):
                    mask=base & ((fam==f) if f!='overall' else True); n=int(mask.sum())
                    if n<2 or (f!='overall' and sum(solvable&(fam==f))<2):
                        print('A',h,r,view,f,n,'UNIDENTIFIABLE'); continue
                    z=correlation_bootstrap(x[mask,:,i,j],y[mask],fam[mask]); stats[view,f]=z
                    print('A',h,r,view,f,n,*[' '.join(f'{v:.9f}' if k<3 else str(v) for k,v in enumerate(a)) for a in z])
            passed=gate_a2(stats); gates.append(passed); print('GATE',h,r,'PASS' if passed else 'FAIL')
    print('Gate A2 overall:',any(gates))
    print('Logistic positive control: actual n=4 independent task pairs per comparison, not 16; 16 is a theoretical power diagnostic only.')
    for ref in ('P1','P0'):
        d=(c[fam=='logistic',PROFILES.index(ref)]-c[fam=='logistic',PROFILES.index('P2')])/WORK
        print('CONTROL P2 vs',ref,'n',len(d),'contrasts',d.tolist(),'mean radius CI p',positive_control(d))
    for n in (4,16):
        for a in (.05,.002777777777777778):
            print('FLOOR',n,a,'zero_variance_radius',empirical_bernstein_radius(np.ones(n),a),'best_possible_LCB',empirical_bernstein_ci(np.ones(n),a)[0],'min_two_sided_signflip_p',2**(1-n))
    print('Work terminal actual',sum(r.terminal_actual for r in rows),'trace actual',sum(r.total_actual for r in rows),'extra continuation',sum(r.total_actual-r.terminal_actual for r in rows),'observed attempts',sum(r.observed_attempts for r in rows),'padded attempts',len(rows)*ATTEMPTS-sum(r.observed_attempts for r in rows))
    print('Layer 3 frozen: no learner instantiated, no proposal, no commit, no gate bypass. CI diagnostic, conditional on defined replicates, no multiplicity claim. No Type II rate measured; n=16 impossibility is algebraic for stated alpha only if max LCB <= .02.')
    print(f'elapsed_seconds={time.perf_counter()-start:.3f}')
if __name__=='__main__': main()
