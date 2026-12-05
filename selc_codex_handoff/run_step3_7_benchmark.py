"""Prespecified one-round prior arbitration; small exploratory benchmark."""
import json, time, math
from statistics import mean, median
import numpy as np
from selc.discoverer import run_task, PRIOR_PROFILES
from selc.meta_evolver import PriorMetaEvolver, prior_audit, PRIOR_ENVIRONMENTS, PRIOR_ARMS
from selc.causal import empirical_bernstein_radius, bounded_ci
from selc.testbeds import Task, COUNTERS
from selc.foundation import break_even

FAMILIES=(*PRIOR_ENVIRONMENTS,'rosenbrock')
METHODS=('uniform','prior','sobol','adaptive','gp')
N=16; WORK=100000; ATTEMPTS=96; TRAIN_WORK=80000; TRAIN_ATTEMPTS=28; HORIZON=9000; BRANCH_ATTEMPTS=8

def manifest(families,n,seed):
    rng=np.random.default_rng(seed)
    return tuple((Task(f,int(rng.integers(0,2**32))),int(rng.integers(0,2**32))) for f in families for _ in range(n))
TRAIN=manifest(PRIOR_ENVIRONMENTS,len(PRIOR_ARMS)*N,37001)
ASSIGNED=tuple(a for e in PRIOR_ENVIRONMENTS for a in PRIOR_ARMS for _ in range(N))
VALID=manifest(PRIOR_ENVIRONMENTS,4,37002)
TEST=manifest(FAMILIES,4,37003)
assert len({(t.family,t.seed) for t,s in TRAIN+VALID+TEST})==len(TRAIN+VALID+TEST)

def bootstrap(d):
    # Paired stratified bootstrap: preserve four tasks per family, resample pairs.
    d=np.asarray(d,float).reshape(4,4); rng=np.random.default_rng(37004)
    i=rng.integers(0,4,(10000,4,4)); x=d[np.arange(4)[None,:,None],i].mean(axis=(1,2))
    return tuple(np.quantile(x,[.025,.975]))

def main():
    start=time.perf_counter(); meta=PriorMetaEvolver(); audits=[]; cnt=dict.fromkeys(COUNTERS,0)
    print('SELC Step 3.7 | preregistered discrete prior comparison | exploratory, not confirmatory')
    print('Profiles:',json.dumps({k:v.distributions for k,v in PRIOR_PROFILES.items()}))
    print(f'train={len(TRAIN)} ({N}/cell); validation={len(VALID)}; test={len(TEST)}; alpha={meta.alpha}; per-cell alpha={meta.interval_alpha}; min_gain={meta.min_gain}; equivalence={meta.tolerance}')
    print(f'deployment/validation caps per policy: work={WORK} attempts={ATTEMPTS}; training cap per paired unit={TRAIN_WORK}/{TRAIN_ATTEMPTS}; branch cap={HORIZON}/{BRANCH_ATTEMPTS}')
    print('Same empty snapshot, same fit/select data, mechanism-indexed common random streams. Whole prior applied for both branches. Reward=top-three threshold-normalized selection quality; no hidden test evaluation in audits.')
    print('Fixed methods have zero meta-training (fixed by design); no fictitious training work. Equal per-task deployment caps, not equal total expenditure or tuning opportunities. Rosenbrock excluded from training/validation; fixed fallback there.')
    print('Manifests:',json.dumps({k:[(t.family,t.seed,s) for t,s in v] for k,v in [('train',TRAIN),('validation',VALID),('test',TEST)]}))
    for (t,s),a in zip(TRAIN,ASSIGNED):
        au=prior_audit(t,s,a,TRAIN_WORK,TRAIN_ATTEMPTS,HORIZON,BRANCH_ATTEMPTS); meta.record(t,a,au.contrast); audits.append(au)
        for k in COUNTERS: cnt[k]+=au.counts[k]
        print(f'audit {t.family} {t.seed} {a}: contrast={au.contrast!r} actual={au.actual} charged={au.charged} reserved={au.reserved} branch_work={au.branch_work} counts={au.counts}')
    print('audit counts:',len(audits),'nonzero:',sum(abs(a.contrast)>1e-12 for a in audits),'positive:',sum(a.contrast>1e-12 for a in audits),'negative:',sum(a.contrast< -1e-12 for a in audits),'zero:',sum(abs(a.contrast)<=1e-12 for a in audits))
    print('training counters:',cnt)
    proposal,diag=meta.propose(); print('CAUSAL INTERVALS (mean and EB/Hoeffding radii; EB bounds; all simultaneous)')
    for a in PRIOR_ARMS:
        for e,ci in zip(PRIOR_ENVIRONMENTS,diag[a]['intervals']):
            v=meta.evidence[(a,e)]; r=empirical_bernstein_radius(v,meta.interval_alpha); h=math.sqrt(2*math.log(2/meta.interval_alpha)/len(v)); hc=bounded_ci(v,meta.interval_alpha)
            print(f'{a} {e} n={len(v)} mean={mean(v)!r} EB_radius={r!r} H_radius={h!r} EB_LCB={ci[0]!r} EB_UCB={ci[1]!r} H_CI={hc!r}')
        print('eligibility',a,diag[a])
    print('zero variance EB radius at n=16:',empirical_bernstein_radius([0.]*N,meta.interval_alpha))
    print('causal proposal:',proposal)
    validation_actual=0; validation_reserved=0
    if proposal:
        ok,pairs,details=meta.verify_and_commit(proposal,VALID,WORK,ATTEMPTS)
        validation_actual=sum(a.actual_work+b.actual_work for _,a,b in pairs); validation_reserved=2*len(pairs)*WORK
        print('independent validation:',ok,details)
    else: print('independent validation: NOT RUN; no causally authorized proposal (LCBs N/A)')
    print('prior audit log:',json.dumps(meta.audit_log)); print('final profile:',meta.profile,'weights:',PRIOR_PROFILES[meta.profile].weights)
    print('training elapsed=',time.perf_counter()-start,flush=True)
    results={}
    for m in METHODS:
        rows=[]
        for t,s in TEST:
            profile=meta.profile_for(t) if m=='adaptive' else None
            r=run_task(t,s,method='prior' if m=='adaptive' else m,prior_profile=profile,work_limit=WORK,attempt_limit=ATTEMPTS)
            assert r.actual_work==sum(r.counts.values())<=WORK and r.counts['N_attempt']<=ATTEMPTS
            rows.append(r)
            print(f'test {m} {t.family} {t.seed} search={s} profile={profile} success={int(r.success)} capped_work={r.discovery_cost} attempts={r.attempt_cost} actual={r.actual_work} selection={r.error!r} heldout={r.heldout_error!r} counters={r.counts}')
        results[m]=rows
        print('completed',m,'elapsed=',time.perf_counter()-start,flush=True)
    ref=results['prior']; print('OVERALL | method successes rate mean_capped_work mean_capped_attempts mean_actual_work NTR mean_delta median_delta paired_bootstrap95')
    for m,rs in results.items():
        d=[r.discovery_cost-b.discovery_cost for r,b in zip(rs,ref)]; ntr=mean((x>0 or (b.success and not r.success)) for x,r,b in zip(d,rs,ref))
        print(f'{m} {sum(r.success for r in rs)}/16 {mean(r.success for r in rs):.4f} {mean(r.discovery_cost for r in rs):.4f} {mean(r.attempt_cost for r in rs):.4f} {mean(r.actual_work for r in rs):.4f} {ntr:.4f} {mean(d):.4f} {median(d):.4f} {bootstrap(d)}')
    print('PER FAMILY:',' '.join(METHODS))
    for f in FAMILIES:
        print(f,' '.join(str(sum(r.success for r,(t,_) in zip(results[m],TEST) if t.family==f))+'/4' for m in METHODS))
    actual=sum(a.actual for a in audits); charged=sum(a.charged for a in audits); reserved=sum(a.reserved for a in audits); branch=sum(sum(a.branch_work) for a in audits)
    print(f'OVERHEAD: training_actual={actual} training_charged={charged} branch_actual={branch} branch_reserved={reserved} unused={reserved-branch} preparation={actual-branch} validation_actual={validation_actual} validation_reserved={validation_reserved}')
    print('END-TO-END method meta_actual meta_charged deployment_actual total_actual total_charged')
    for m,rs in results.items():
        aa=actual+validation_actual if m=='adaptive' else 0; cc=charged+validation_actual if m=='adaptive' else 0; dep=sum(r.actual_work for r in rs)
        print(m,aa,cc,dep,aa+dep,cc+dep)
    b=mean(r.discovery_cost for r in ref); a=mean(r.discovery_cost for r in results['adaptive']); print('break_even actual/charged:',break_even(actual+validation_actual,b,a),break_even(charged+validation_actual,b,a))
    print('paired delta = method minus fixed; negative is better. Stratified percentile paired bootstrap diagnostic only; no correction across methods; zero CI on identical fallback is not evidence of generalization.')
    print(f'elapsed_seconds={time.perf_counter()-start:.3f}')

if __name__=='__main__': main()
