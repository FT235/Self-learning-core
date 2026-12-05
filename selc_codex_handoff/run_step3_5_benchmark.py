"""Prospectively balanced Step 3.5 diagnostic; not confirmatory evidence.
Run from project root: python run_step3_5_benchmark.py
"""
import math, json, time
from statistics import mean
import numpy as np
from selc.testbeds import Task, COUNTERS
from selc.discoverer import run_task, UNIFORM, ACTIONS
from selc.causal import bounded_ci, empirical_bernstein_radius, transfer_eligible
from selc.meta_evolver import MetaEvolver, balanced_training_probe, GLOBAL_CONTEXT, REFERENCE

FAMILIES=('logistic','lotka','sphere','rosenbrock')
CAUSAL_FAMILIES=FAMILIES[:3]
TARGET_ACTIONS=('delete','crossover')  # chosen prospectively from Step 3.4 diagnostics
CELL_N=16
TRAIN_WORK=80000; TRAIN_ATTEMPTS=28
WORK=100000; ATTEMPTS=96; HORIZON=9000
METHODS=('Random Symbolic Search','Fixed-Policy GP','Full SELC')

def manifest(families,n,seed):
    rng=np.random.default_rng(seed)
    return tuple((Task(f,int(rng.integers(0,2**32))),int(rng.integers(0,2**32))) for f in families for _ in range(n))
TRAIN=manifest(CAUSAL_FAMILIES,len(TARGET_ACTIONS)*CELL_N,35001)
ASSIGNED=tuple(a for f in CAUSAL_FAMILIES for a in TARGET_ACTIONS for _ in range(CELL_N))
VALID=manifest(CAUSAL_FAMILIES,4,35002)
TEST=manifest(FAMILIES,4,35003)
assert len({t.seed for t,s in TRAIN+VALID+TEST})==len(TRAIN+VALID+TEST)

def add_counts(dst,src):
    for k in COUNTERS: dst[k]+=src[k]

def summary(rs,ref):
    counts=dict.fromkeys(COUNTERS,0)
    for r in rs: add_counts(counts,r.counts)
    return dict(success=sum(r.success for r in rs),n=len(rs),rate=mean(r.success for r in rs),
                work=mean(r.discovery_cost for r in rs),attempts=mean(r.attempt_cost for r in rs),
                ntr=mean(r.discovery_cost>b.discovery_cost or (b.success and not r.success) for r,b in zip(rs,ref)),
                actual=sum(counts.values()),counters=counts)

def main():
    start=time.perf_counter(); meta=MetaEvolver(CAUSAL_FAMILIES,interval_method='bernstein')
    print('SELC Step 3.5 | equal-cap diagnostic | NOT confirmatory')
    print(f'families={FAMILIES}; train={len(TRAIN)} validation={len(VALID)} test={len(TEST)}')
    print(f'planned n={CELL_N}/cell; causal families={CAUSAL_FAMILIES}; targeted actions={TARGET_ACTIONS}; reference={REFERENCE}')
    print(f'train caps: work={TRAIN_WORK} attempts={TRAIN_ATTEMPTS}; deployment caps: work={WORK} attempts={ATTEMPTS}; branch caps: work={HORIZON} attempts=8')
    print('work=N_attempt+N_f+N_ODE+N_AST; unsuccessful runs receive full caps in primary cost metrics')
    print('ODE: two separated ICs in each fit and select split, max per-trajectory search MSE, original pooled held-out MSE, 2x model code penalty')
    print('ODE held-out threshold=.001; OPT normalized shortfall threshold=.08; same evaluators and fitting for all methods')
    print('Training allocations equal caps, not equivalent tuning opportunities; fixed baselines do not adapt.')
    print('Empirical Bernstein: iid paired task contrasts [-1,1], two-sided alpha/2 per tail, no post-hoc bound choice. Original independent policy gate unchanged.')
    print('Rosenbrock outside transfer domain: always baseline fallback.')
    print('manifests:',json.dumps({name:[(t.family,t.seed,s) for t,s in seq] for name,seq in [('train',TRAIN),('validation',VALID),('test',TEST)]}))
    charged={}; actual={}; audits=[]; counters={}
    for m in METHODS:
        cnt=dict.fromkeys(COUNTERS,0); charge=0
        for i,(t,s) in enumerate(TRAIN):
            if m==METHODS[2]:
                a=ASSIGNED[i]; c,w,au=balanced_training_probe(t,s,meta,a,TRAIN_WORK,TRAIN_ATTEMPTS,HORIZON)
                assert sum(c.values())<=w<=TRAIN_WORK and c['N_attempt']<=TRAIN_ATTEMPTS
                add_counts(cnt,c); charge+=w
                if au is not None: audits.append(au)
                print(f'audit {t.family} {t.seed} {a}: '+(f'contrast={au.contrast!r} actual={au.actual} reserved={au.reserved} counts={au.counts!r}' if au else 'unsupported; no replacement'))
            else:
                r=run_task(t,s,method='random' if m==METHODS[0] else 'gp',work_limit=TRAIN_WORK,attempt_limit=TRAIN_ATTEMPTS)
                assert r.actual_work<=TRAIN_WORK and r.counts['N_attempt']<=TRAIN_ATTEMPTS
                add_counts(cnt,r.counts); charge+=r.actual_work
        charged[m]=charge; actual[m]=sum(cnt.values()); counters[m]=cnt
        print(f'training {m}: charged={charge}, actual={actual[m]}, elapsed={time.perf_counter()-start:.3f}',flush=True)
    print('training counters:',json.dumps(counters))
    branch_actual=sum(a.actual for a in audits); branch_reserved=sum(a.reserved for a in audits)
    print(f'audits={len(audits)}/{len(TRAIN)}; nonzero={sum(abs(a.contrast)>1e-12 for a in audits)}; positive={sum(a.contrast>1e-12 for a in audits)}; negative={sum(a.contrast< -1e-12 for a in audits)}; zero={sum(abs(a.contrast)<=1e-12 for a in audits)}')
    print(f'actual branch work={branch_actual}; reserved={branch_reserved}; unused={branch_reserved-branch_actual}; branch attempts={sum(a.counts["N_attempt"] for a in audits)}')
    proposals,diag=meta.propose()
    alpha=meta.alpha/(meta.rounds*(meta.rounds+1)*max(1,len(diag))*len(ACTIONS)*len(meta.environments))
    print(f'alpha={meta.alpha!r}, allocated alpha={alpha!r}, min_gain={meta.min_gain}, tolerance={meta.tolerance}, contexts={len(diag)}')
    print('action environment n mean EB_radius H_radius EB_LCB EB_UCB H_LCB H_UCB')
    maxn=0
    for a in ACTIONS:
        intervals=[]
        for e in CAUSAL_FAMILIES:
            v=meta.evidence.get((GLOBAL_CONTEXT,a,e),[]); maxn=max(maxn,len(v))
            eb=(0.,0.) if a==REFERENCE else meta.effect_interval(v,alpha); intervals.append(eb)
            hr=math.sqrt(2*math.log(2/alpha)/len(v)) if v else (0. if a==REFERENCE else math.inf)
            er=0. if a==REFERENCE else empirical_bernstein_radius(v,alpha)
            h=(0.,0.) if a==REFERENCE else bounded_ci(v,alpha) if v else (-1.,1.)
            print(f'{a} {e} {len(v)} {float(np.mean(v)) if v else None!r} {er!r} {hr!r} {eb[0]!r} {eb[1]!r} {h[0]!r} {h[1]!r}')
        if a!=REFERENCE: print(f'eligibility {a}: {transfer_eligible(intervals,meta.min_gain,meta.tolerance)}')
    print('largest cell n:',maxn)
    constant=14*math.log(4/alpha)/3
    print('zero-variance EB radius at largest cell:',constant/(maxn-1) if maxn>1 else math.inf)
    print('necessary n for positive gain at mean=1:',math.floor(constant/(1-meta.min_gain))+2)
    print('necessary n for equivalence width at boundary mean=1:',math.ceil(constant/meta.tolerance)+1)
    print('necessary n for equivalence width at interior mean:',math.ceil(2*constant/meta.tolerance)+1)
    print('causal diagnostics:',repr(diag)); print('proposed policies:',{repr(z):p.tolist() for z,p in proposals.items()})
    val=dict.fromkeys(METHODS,0)
    if proposals:
        accepted,pairs,details=meta.verify_and_commit(proposals,VALID,WORK,ATTEMPTS)
        val[METHODS[2]]=sum(a.actual_work+b.actual_work for _,a,b in pairs)
        for m in METHODS[:2]:
            val[m]=sum(run_task(t,s+o,method='random' if m==METHODS[0] else 'gp',work_limit=WORK,attempt_limit=ATTEMPTS).actual_work for t,s in VALID for o in (0,10000))
        print('independent validation:',repr(details))
    else:
        accepted=False; print('independent validation: NOT RUN; no causal proposal; independent LCBs=N/A')
    print('policy authorized:',accepted); print('final action probabilities:',dict(zip(ACTIONS,meta.policies.get(GLOBAL_CONTEXT,UNIFORM).tolist())))
    print('validation work:',json.dumps(val))
    results={}
    for m in METHODS:
        results[m]=[run_task(t,s,policy=meta.policy_for(t) if m==METHODS[2] else UNIFORM,method='random' if m==METHODS[0] else 'gp',work_limit=WORK,attempt_limit=ATTEMPTS) for t,s in TEST]
        assert all(r.actual_work<=WORK and r.counts['N_attempt']<=ATTEMPTS for r in results[m])
        print(f'deployment {m}: elapsed={time.perf_counter()-start:.3f}',flush=True)
    ref=results[METHODS[1]]
    for m in METHODS: print(m+': '+json.dumps(summary(results[m],ref)))
    print('family | Random | GP | SELC (successes/n)')
    for f in FAMILIES:
        idx=[i for i,(t,s) in enumerate(TEST) if t.family==f]
        print(f+' | '+' | '.join(f'{sum(results[m][i].success for i in idx)}/{len(idx)}' for m in METHODS))
        print('mean selection error '+f+': '+' | '.join(repr(mean(results[m][i].error for i in idx)) for m in METHODS))
    print('paired records: family, seed, method: success, capped_work, capped_attempts, selection_error, heldout_error')
    for i,(t,s) in enumerate(TEST):
        print(f'{t.family} {t.seed}: '+' | '.join(f'{m}={int(results[m][i].success)},{results[m][i].discovery_cost},{results[m][i].attempt_cost},{results[m][i].error!r},{results[m][i].heldout_error!r}' for m in METHODS))
    print('method | success | mean capped work | NTR vs GP | train actual | train charged | validation | test actual | total actual | total charged')
    for m in METHODS:
        v=summary(results[m],ref)
        print(f'{m} | {v["success"]}/{v["n"]} ({v["rate"]:.2%}) | {v["work"]:.3f} | {v["ntr"]:.2%} | {actual[m]} | {charged[m]} | {val[m]} | {v["actual"]} | {actual[m]+val[m]+v["actual"]} | {charged[m]+val[m]+v["actual"]}')
    oa=actual[METHODS[2]]+val[METHODS[2]]-actual[METHODS[1]]-val[METHODS[1]]
    oc=charged[METHODS[2]]+val[METHODS[2]]-charged[METHODS[1]]-val[METHODS[1]]
    saving=mean(r.discovery_cost for r in ref)-mean(r.discovery_cost for r in results[METHODS[2]])
    print(f'additional meta-training+validation overhead actual={oa}, charged={oc}; capped deployment saving={saving!r}')
    print('strict break-even tasks (actual / charged overhead):', (max(0,math.floor(oa/saving)+1),max(0,math.floor(oc/saving)+1)) if saving>0 else 'NONE (no positive savings)')
    print('No transfer under fallback is not proof of safe transfer. Equal caps do not imply equal work. Deterministic operation counts exclude fitting arithmetic, tree manipulation, and statistical overhead.')
    print(f'elapsed_seconds={time.perf_counter()-start:.3f}')

if __name__=='__main__': main()
