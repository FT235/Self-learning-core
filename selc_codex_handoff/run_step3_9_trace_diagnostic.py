"""Read saved traces only: no re-execution or policy changes."""
import json
import numpy as np
from run_step3_9_benchmark import HORIZONS, PROFILES, twed, rpdr
from selc.testbeds import Task

def main():
    with open('logs/step3_9_trajectories.jsonl') as f: rows=[json.loads(line) for line in f]
    lotka=[r for r in rows if r['family']=='lotka']
    assert len(rows)==80 and len(lotka)==20 and not any(r['success'] for r in lotka)
    print('Lotka: 20 trajectories, 4 tasks, 0 successes; every terminal capped cost=100000.')
    print('H reward mean_arm_score mean_abs_paired_contrast nonzero_contrasts_of_16 terminal_rho')
    for h in HORIZONS:
        for name,fn in [('TWED',twed),('RPDR',rpdr)]:
            groups={}
            for r in lotka:
                e=[float('inf') if v is None else v for v in r['errors'][:h]]
                groups.setdefault((r['task_seed'],r['search_seed']),{})[r['profile']]=fn(e,Task('lotka',r['task_seed']).threshold)
            x=np.array([[g[p] for p in PROFILES] for g in groups.values()]); d=x[:,1:]-x[:,:1]
            print(h,name,f'{x.mean():.9f}',f'{np.abs(d).mean():.9f}',np.count_nonzero(d),'UNIDENTIFIABLE')
    print('Finite error snapshots and median best-so-far selection MSE across all 20 Lotka runs:')
    for h in (*HORIZONS,96):
        a=np.array([float('inf') if r['errors'][h-1] is None else r['errors'][h-1] for r in lotka]); finite=a[np.isfinite(a)]
        print(h,len(finite),float(np.median(finite)) if len(finite) else 'UNDEFINED')
    print('All trajectory records have 96 observed attempts:',all(r['observed_attempts']==96 for r in rows))
    print('Distinct tasks:',len({(r['family'],r['task_seed'],r['search_seed']) for r in rows}))
    print('No additional discovery evaluations performed.')
if __name__=='__main__': main()
