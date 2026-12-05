"""Frozen Layer-2 arbitration. No meta-training, interventions or policy updates."""
import json
import time
from collections import Counter
from statistics import mean
import numpy as np
from selc.discoverer import run_task, ARBITRATION_MODES
from selc.testbeds import Task

FAMILIES=('logistic','lotka','sphere','rosenbrock')
LABELS=dict(zip(ARBITRATION_MODES,('Uniform Random','Sobol','Mutation Only','Crossover Only','Structural Priors','Full GP')))
WORK=100000
ATTEMPTS=96
VERIFY=6000
MANIFEST_SEED=36003

def manifest():
    rng=np.random.default_rng(MANIFEST_SEED)
    return tuple((Task(f,int(rng.integers(0,2**32))),int(rng.integers(0,2**32))) for f in FAMILIES for _ in range(4))

def summary(rows):
    return (sum(r.success for r in rows),mean(r.discovery_cost for r in rows),mean(r.attempt_cost for r in rows),mean(r.actual_work for r in rows))

def main():
    start=time.perf_counter(); tasks=manifest(); results={}
    print('SELC Step 3.6 | prospective six-mechanism arbitration | exploratory, NOT confirmatory')
    print(f'manifest seed={MANIFEST_SEED}; tasks={len(tasks)}; four per family; work cap={WORK}; attempt cap={ATTEMPTS}; verification reserve={VERIFY}')
    print('Layer 3 frozen: no meta-evolver instantiated, no causal audits, no policy updates.')
    print('All methods share AST support, original fitter, domain checks, bloat caps, ODE multi-trajectory scoring and one final verification.')
    print('Uniform Random and Sobol share fixed-coordinate decoder: equal local production probabilities, not uniform complete trees.')
    print('Sobol: seeded scrambled SciPy Sobol, power-of-two block; consume prefix; coordinates drive structural/monomial/initial coefficient choices only.')
    print('Structural Priors uses exact legacy weighted restart grammar (65% polynomial; max two degree<=2 monomials), no evolution. Same restart law as Full GP and restricted GP.')
    print('Mutation Only: charged random bootstrap until first valid population; then replace/point/delete only. Crossover Only: charged bootstrap until two distinct valid candidates; then crossover only.')
    print('Coefficient perturbations identical across modes, including crossover-only (structural isolation only). Full GP unchanged from Step 3.5.')
    print('Work=N_attempt+N_f+N_ODE+N_AST. Failures receive full caps in censored costs. Actual work includes preparation, fitting, selection, verification. Sampling and fitting arithmetic overhead not individually charged.')
    print('Manifest:',json.dumps([(t.family,t.seed,s) for t,s in tasks]))
    for m in ARBITRATION_MODES:
        rows=[]; action_counts=Counter(); status_counts=Counter(); counters=Counter()
        for t,s in tasks:
            r=run_task(t,s,method=m,work_limit=WORK,attempt_limit=ATTEMPTS,verify_reserve=VERIFY)
            assert r.actual_work==sum(r.counts.values())<=WORK
            assert r.counts['N_attempt']<=ATTEMPTS
            action_counts.update(a for a,_ in r.state.history); status_counts.update(st for _,st in r.state.history); counters.update(r.counts)
            rows.append(r)
            print(f'{m} {t.family} task={t.seed} search={s} success={int(r.success)} capped_work={r.discovery_cost} capped_attempts={r.attempt_cost} actual_work={r.actual_work} selection_error={r.error!r} heldout_error={r.heldout_error!r} counters={json.dumps(r.counts)} actions={json.dumps(dict(Counter(a for a,_ in r.state.history)))}')
        results[m]=rows
        print(f'aggregate {m}: counters={json.dumps(dict(counters))} structural_actions={json.dumps(dict(action_counts))} statuses={json.dumps(dict(status_counts))} elapsed={time.perf_counter()-start:.3f}',flush=True)
    print('\nOVERALL ARBITRATION (16 tasks per method)')
    print(f'{"Method":<20} {"Success":>12} {"Mean cap work":>15} {"Mean attempts":>15} {"Mean actual":>15}')
    for m,rows in results.items():
        n,w,a,actual=summary(rows)
        print(f'{LABELS[m]:<20} {n:2d}/16 {n/16:5.1%} {w:15.4f} {a:15.4f} {actual:15.4f}')
    print('\nPER FAMILY (successes out of 4)')
    print(f'{"Family":<16} '+ ' '.join(f'{m:>10}' for m in ARBITRATION_MODES))
    for family in FAMILIES:
        idx=[i for i,(t,_) in enumerate(tasks) if t.family==family]
        print(f'{family:<16} '+ ' '.join(f'{sum(results[m][i].success for i in idx):>8}/4' for m in ARBITRATION_MODES))
    print('\nPAIRED COMPARISONS VS GP (lower capped work = win)')
    print('method | cost wins/ties/losses | success-only wins/losses')
    for m,rows in results.items():
        if m=='gp': continue
        gp=results['gp']; diffs=[x.discovery_cost-y.discovery_cost for x,y in zip(rows,gp)]
        print(f'{m} | {sum(d<0 for d in diffs)}/{sum(d==0 for d in diffs)}/{sum(d>0 for d in diffs)} | {sum(x.success and not y.success for x,y in zip(rows,gp))}/{sum(y.success and not x.success for x,y in zip(rows,gp))}')
    print('Interpretation: 16 paired tasks, no inferential superiority claim. Prior-vs-GP isolates evolution with the same weighted restart grammar; Uniform-vs-Sobol isolates the sampling sequence. Cross-group comparisons also change production probabilities.')
    print(f'elapsed_seconds={time.perf_counter()-start:.3f}')

if __name__=='__main__': main()
