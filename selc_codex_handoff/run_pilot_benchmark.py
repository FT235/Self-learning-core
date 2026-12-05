"""Small preregistered-style pilot, not a statistical certification.
Run from project root: python run_pilot_benchmark.py
All algorithms get identical per-task caps and identical task/seed manifests.
No tuning on the final test set. Costs include generation and verification.
"""
import json
import time
from statistics import mean
import numpy as np
from selc.testbeds import Task,COUNTERS
from selc.discoverer import run_task,UNIFORM
from selc.meta_evolver import MetaEvolver,training_probe

FAMILIES=('logistic','lotka','sphere','rosenbrock')
WORK=30000
ATTEMPTS=24
HORIZON=3500
TRAIN=tuple((Task(f,1000+j),700+j) for f in FAMILIES for j in range(2))
VALID=tuple((Task(f,2000+j),800+j) for f in FAMILIES for j in range(2))
TEST=tuple((Task(f,3000+j),900+j) for f in FAMILIES for j in range(3))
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
    print('SELC Step 3.2 | deterministic equal-cap pilot | NOT a confirmatory benchmark')
    print(f'families={FAMILIES} train={len(TRAIN)} validation={len(VALID)} sealed_test={len(TEST)}')
    print(f'per-task caps: work={WORK}, candidate attempts={ATTEMPTS}; paired branch work={HORIZON}')
    print('work=N_attempt+N_f+N_ODE+N_AST; unsuccessful runs charged full caps in primary costs')
    print('ODE success: held-out trajectory MSE <= 0.001; OPT success: held-out normalized target shortfall <= 0.08')
    print('OPT target=min(-0.15, best initial probe normalized value); no hidden optimum supplied')
    print('Training allocations are equal caps; fixed baselines cannot adapt by definition.')
    training={}; training_counters={}; audits=[]
    for method in METHODS:
        used=0; cnt=dict.fromkeys(COUNTERS,0)
        for task,seed in TRAIN:
            if method=='Full SELC':
                c,w,a=training_probe(task,seed,meta,WORK,ATTEMPTS,HORIZON); used+=w; add_counts(cnt,c)
                if a is not None: audits.append(a)
            else:
                r=run_task(task,seed,method='random' if method==METHODS[0] else 'gp',work_limit=WORK,attempt_limit=ATTEMPTS); used+=r.actual_work; add_counts(cnt,r.counts)
        training[method]=used; training_counters[method]=cnt
    print('training charged work:',json.dumps(training))
    print('training actual counters:',json.dumps(training_counters))
    print(f'paired audits={len(audits)}, branch actual work={sum(a.actual for a in audits)}, reserved={sum(a.reserved for a in audits)}')
    print('audit contrasts:',json.dumps([round(a.contrast,8) for a in audits]))
    proposals,diag=meta.propose()
    print(f'context strata={len(diag)}, causal-invariance proposals={len(proposals)}')
    validation_work=dict.fromkeys(METHODS,0)
    if proposals:
        accepted,pairs,details=meta.verify_and_commit(proposals,VALID,WORK,ATTEMPTS)
        validation_work['Full SELC']=sum(a.actual_work+b.actual_work for _,a,b in pairs)
        for method in METHODS[:2]:
            validation_work[method]=sum(run_task(t,s+offset,method='random' if method==METHODS[0] else 'gp',work_limit=WORK,attempt_limit=ATTEMPTS).actual_work for t,s in VALID for offset in (0,10000))
        print('validation gate:',json.dumps(details))
    else: accepted=False; print('validation gate: ABSTAIN (no eligible causal-invariant proposal; all methods skip validation)')
    print('validation charged work:',json.dumps(validation_work))
    print(f'policy committed={accepted}; transferred contexts={len(meta.policies)}')
    print('deployment: frozen policy, no cross-task updates or final-test feedback')
    results={}
    for method in METHODS:
        results[method]=[run_task(t,s,policy=meta.policy if method==METHODS[2] else UNIFORM,method='random' if method==METHODS[0] else 'gp',work_limit=WORK,attempt_limit=ATTEMPTS) for t,s in TEST]
    ref=results[METHODS[1]]
    for method in METHODS:
        print(method+': '+json.dumps(summary(results[method],ref)))
    print('per-family successes (Random / GP / SELC):')
    for f in FAMILIES:
        ids=[i for i,(t,s) in enumerate(TEST) if t.family==f]
        print(f'  {f}: '+ ' / '.join(f'{sum(results[m][i].success for i in ids)}/{len(ids)}' for m in METHODS))
    print('paired test records (family, task_seed, method, success, capped_work, capped_attempts):')
    for i,(t,s) in enumerate(TEST):
        print('  '+str((t.family,t.seed))+': '+ ' | '.join(f'{m}={int(results[m][i].success)},{results[m][i].discovery_cost},{results[m][i].attempt_cost}' for m in METHODS))
    print('total charged work (train + validation + actual test):',json.dumps({m:training[m]+validation_work[m]+sum(r.actual_work for r in results[m]) for m in METHODS}))
    print(f'elapsed_seconds={time.perf_counter()-start:.3f}')
    print('Interpretation: zero observed negative transfer under fallback is not proof of safe transfer or self-evolution.')

if __name__=='__main__': main()
