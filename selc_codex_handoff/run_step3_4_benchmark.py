"""Step 3.4 balanced prospective pilot, not a statistical certification.
Run from project root: python run_step3_4_benchmark.py
All algorithms get identical per-task caps and identical task/seed manifests.
No tuning on the final test set. Costs include generation and verification.
"""
import json
import math
import time
from statistics import mean
import numpy as np
from selc.testbeds import Task,COUNTERS
from selc.discoverer import run_task,UNIFORM,ACTIONS
from selc.causal import bounded_ci,transfer_eligible
from selc.meta_evolver import REFERENCE
from selc.meta_evolver import MetaEvolver,balanced_training_probe

FAMILIES=('logistic','lotka','sphere','rosenbrock')
TRAIN_WORK=80000
TRAIN_ATTEMPTS=32
WORK=100000
ATTEMPTS=96
HORIZON=9000
TRAIN=tuple((Task(f,21000+j),2700+j) for f in FAMILIES for j in range(12))
VALID=tuple((Task(f,22000+j),2800+j) for f in FAMILIES for j in range(4))
TEST=tuple((Task(f,23000+j),2900+j) for f in FAMILIES for j in range(4))
METHODS=('Random Symbolic Search','Fixed-Policy GP','Full SELC')

def add_counts(target,source):
    for k in COUNTERS: target[k]+=source[k]

def summary(results,reference):
    n=len(results); cnt=dict.fromkeys(COUNTERS,0)
    for r in results: add_counts(cnt,r.counts)
    return {'successes':sum(r.success for r in results),'tasks':n,
            'success_rate':round(mean(r.success for r in results),6),
            'mean_capped_work':round(mean(r.discovery_cost for r in results),3),
            'mean_capped_attempts':round(mean(r.attempt_cost for r in results),3),
            'negative_transfer_rate_vs_fixed_gp':round(mean((r.discovery_cost>b.discovery_cost) or (b.success and not r.success) for r,b in zip(results,reference)),6),
            'total_actual_work':sum(r.actual_work for r in results),'counters':cnt}

def main():
    start=time.perf_counter(); meta=MetaEvolver(FAMILIES)
    print('SELC Step 3.4 | deterministic equal-cap pilot | NOT a confirmatory benchmark')
    print(f'families={FAMILIES} train={len(TRAIN)} validation={len(VALID)} sealed_test={len(TEST)}')
    print(f'train caps: work={TRAIN_WORK}, attempts={TRAIN_ATTEMPTS}; validation/test caps: work={WORK}, attempts={ATTEMPTS}; paired branch work={HORIZON}; branch attempt cap=8')
    print('work=N_attempt+N_f+N_ODE+N_AST; unsuccessful runs charged full caps in primary costs')
    print('ODE success: held-out trajectory MSE <= 0.001; OPT success: held-out normalized target shortfall <= 0.08')
    print('OPT target=min(-0.15, best initial probe normalized value); no hidden optimum supplied')
    print('Training allocations are equal caps; fixed baselines cannot adapt by definition.')
    training={}; training_counters={}; audits=[]
    for method in METHODS:
        used=0; cnt=dict.fromkeys(COUNTERS,0)
        for task,seed in TRAIN:
            if method=='Full SELC':
                assigned=('point','delete','crossover')[(task.seed-21000)%3]
                c,w,a=balanced_training_probe(task,seed,meta,assigned,TRAIN_WORK,TRAIN_ATTEMPTS,HORIZON); used+=w; add_counts(cnt,c)
                print(f"assigned {task.family} {task.seed}: action={assigned}, supported={a is not None}")
                if a is not None:
                    audits.append(a)
                    print(f"audit {task.family} {task.seed}: contrast={a.contrast!r}, work={a.actual}, reserved={a.reserved}, branches={a.branch_work}")
            else:
                r=run_task(task,seed,method='random' if method==METHODS[0] else 'gp',work_limit=TRAIN_WORK,attempt_limit=TRAIN_ATTEMPTS); used+=r.actual_work; add_counts(cnt,r.counts)
        assert used<=len(TRAIN)*TRAIN_WORK and cnt["N_attempt"]<=len(TRAIN)*TRAIN_ATTEMPTS
        training[method]=used; training_counters[method]=cnt
        print(f"training completed: {method}; charged={used}; actual={sum(cnt.values())}",flush=True)
    print('training charged work:',json.dumps(training))
    print('training actual counters:',json.dumps(training_counters))
    print(f'paired audits={len(audits)}, branch actual work={sum(a.actual for a in audits)}, reserved={sum(a.reserved for a in audits)}')
    print('audit contrasts:',json.dumps([a.contrast for a in audits]))
    print(f'nonzero contrasts (abs > 1e-12)={sum(abs(a.contrast)>1e-12 for a in audits)}/{len(audits)}; positive={sum(a.contrast>1e-12 for a in audits)}; negative={sum(a.contrast<-1e-12 for a in audits)}')
    print('branch actual attempts:',sum(a.counts['N_attempt'] for a in audits))
    proposals,diag=meta.propose()
    # Report the exact existing gate intervals, not a second acceptance route.
    alpha=meta.alpha/(meta.rounds*(meta.rounds+1)*max(1,len(diag))*len(ACTIONS)*len(meta.environments))
    print(f"causal interval alpha={alpha!r}, min_gain={meta.min_gain}, equivalence_tolerance={meta.tolerance}")
    observed=[]; nmax=0
    for z,d in diag.items():
        print(f"context={z!r}; diagnostics={d!r}")
        for a in z[0]:
            intervals=[]
            for e in meta.environments:
                v=meta.evidence.get((z,a,e),[])
                lo,hi=(0.,0.) if a==REFERENCE else bounded_ci(v,alpha) if v else (-1.,1.)
                intervals.append((lo,hi))
                if v: observed.append(lo); nmax=max(nmax,len(v))
                print(f"  {a} {e} n={len(v)} mean={float(np.mean(v)) if v else None!r} LCB={lo!r} UCB={hi!r}")
            if a!=REFERENCE:
                print(f"  {a} worst_LCB={min(x[0] for x in intervals)!r} span={max(x[1] for x in intervals)-min(x[0] for x in intervals)!r} eligible={transfer_eligible(intervals,meta.min_gain,meta.tolerance)}")
    print(f"observed LCB range={min(observed) if observed else None!r}, {max(observed) if observed else None!r}; largest cell n={nmax}")
    if nmax:
        radius=math.sqrt(2*math.log(2/alpha)/nmax)
        print(f"best-case radius={radius!r}; best-case LCB={max(-1.,1-radius)!r}; necessary n per cell for span <= tolerance even at mean=1: {math.ceil(2*math.log(2/alpha)/meta.tolerance**2)}")
    print('proposed probabilities:',{repr(z):p.tolist() for z,p in proposals.items()})
    print(f'context strata={len(diag)}, causal-invariance proposals={len(proposals)}')
    validation_work=dict.fromkeys(METHODS,0)
    if proposals:
        accepted,pairs,details=meta.verify_and_commit(proposals,VALID,WORK,ATTEMPTS)
        validation_work['Full SELC']=sum(a.actual_work+b.actual_work for _,a,b in pairs)
        for method in METHODS[:2]:
            validation_work[method]=sum(run_task(t,s+offset,method='random' if method==METHODS[0] else 'gp',work_limit=WORK,attempt_limit=ATTEMPTS).actual_work for t,s in VALID for offset in (0,10000))
        print('validation gate:',json.dumps(details))
    else: accepted=False; print('validation gate: NOT RUN (no eligible causal-invariant proposal; all methods skip validation); independent policy LCBs=N/A')
    print('validation charged work:',json.dumps(validation_work))
    print(f'policy committed={accepted}; transferred contexts={len(meta.policies)}')
    print('action order:',ACTIONS)
    print('fallback probabilities:',UNIFORM.tolist())
    print('committed probabilities:',{repr(z):p.tolist() for z,p in meta.policies.items()})
    for z in diag:
        p=meta.policies.get(z,UNIFORM); ix=[ACTIONS.index(a) for a in z[0]]; q=p[ix]/p[ix].sum()
        print('effective legal probabilities:',repr(z),dict(zip(z[0],q.tolist())))
    print('deployment: frozen policy, no cross-task updates or final-test feedback')
    results={}
    for method in METHODS:
        results[method]=[run_task(t,s,policy=meta.policy if method==METHODS[2] else UNIFORM,method='random' if method==METHODS[0] else 'gp',work_limit=WORK,attempt_limit=ATTEMPTS) for t,s in TEST]
        assert all(r.actual_work<=WORK and r.counts["N_attempt"]<=ATTEMPTS for r in results[method])
        print(f"deployment completed: {method}; elapsed={time.perf_counter()-start:.3f}",flush=True)
    ref=results[METHODS[1]]
    for method in METHODS:
        print(method+': '+json.dumps(summary(results[method],ref)))
    print('per-family successes (Random / GP / SELC):')
    for f in FAMILIES:
        ids=[i for i,(t,s) in enumerate(TEST) if t.family==f]
        print(f'  {f}: '+ ' / '.join(f'{sum(results[m][i].success for i in ids)}/{len(ids)}' for m in METHODS))
    print('per-family mean selected error (failed and successful, inf means no valid candidate):')
    for f in FAMILIES:
        ids=[i for i,(t,s) in enumerate(TEST) if t.family==f]
        print(f'  {f}: '+ ' / '.join(str(mean(results[m][i].error for i in ids)) for m in METHODS))
    print('paired test records (family, task_seed, method, success, capped_work, capped_attempts):')
    for i,(t,s) in enumerate(TEST):
        print('  '+str((t.family,t.seed))+': '+ ' | '.join(f'{m}={int(results[m][i].success)},{results[m][i].discovery_cost},{results[m][i].attempt_cost}' for m in METHODS))
    print('total charged work (train + validation + actual test):',json.dumps({m:training[m]+validation_work[m]+sum(r.actual_work for r in results[m]) for m in METHODS}))
    print('method | success | capped mean work | NTR vs GP | train+validation charged | test actual')
    for m in METHODS:
        r=summary(results[m],ref); print(f"{m} | {r['successes']}/{r['tasks']} ({r['success_rate']:.2%}) | {r['mean_capped_work']:.3f} | {r['negative_transfer_rate_vs_fixed_gp']:.2%} | {training[m]+validation_work[m]} | {r['total_actual_work']}")
    print('meta overhead charged vs GP:',training[METHODS[2]]+validation_work[METHODS[2]]-training[METHODS[1]]-validation_work[METHODS[1]])
    print('meta overhead actual vs GP:',sum(training_counters[METHODS[2]].values())+validation_work[METHODS[2]]-sum(training_counters[METHODS[1]].values())-validation_work[METHODS[1]])
    saving=mean(r.discovery_cost for r in ref)-mean(r.discovery_cost for r in results[METHODS[2]])
    overhead=training[METHODS[2]]+validation_work[METHODS[2]]-training[METHODS[1]]-validation_work[METHODS[1]]
    print('capped work saving per deployment task:',saving)
    print('strict break-even tasks (charged overhead):',max(0,math.floor(overhead/saving)+1) if saving>0 else 'NONE (no positive savings)')
    print(f'elapsed_seconds={time.perf_counter()-start:.3f}')
    print('Interpretation: zero observed negative transfer under fallback is not proof of safe transfer or self-evolution.')

if __name__=='__main__': main()
