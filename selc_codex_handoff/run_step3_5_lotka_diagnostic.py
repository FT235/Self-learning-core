"""Post-benchmark matched diagnostic, not used for tuning.
Optional argument: original Step 3.4 ZIP path (default ../selc_step3_4.zip).
Same held-out task instances, seeds, caps and verification metric; selection
metrics differ (Step 3.4 pooled vs Step 3.5 worst-trajectory MSE).
"""
import json, subprocess, sys, tempfile, time
from pathlib import Path
from zipfile import ZipFile
from run_step3_5_benchmark import TEST, WORK, ATTEMPTS

DRIVER='''
import json,sys
from selc.testbeds import Task
from selc.discoverer import run_task
for family,tid,seed in json.loads(sys.argv[1]):
    for method in ('random','gp'):
        r=run_task(Task(family,tid),seed,method=method,work_limit=int(sys.argv[2]),attempt_limit=int(sys.argv[3]))
        print(f'{method} {tid} {r.error!r} {r.heldout_error!r} {int(r.error<=.001)} {int(r.success)} {r.actual_work} {r.discovery_cost}',flush=True)
'''

def main():
    start=time.perf_counter(); root=Path(__file__).resolve().parent
    archive=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'selc_step3_4.zip'
    tasks=[(t.family,t.seed,s) for t,s in TEST if t.family=='lotka']
    args=[sys.executable,'-c',DRIVER,json.dumps(tasks),str(WORK),str(ATTEMPTS)]
    print('Matched Lotka diagnostic; identical tasks/search seeds; no tuning. Prior pooled selection vs new worst-trajectory selection; held-out pooled MSE unchanged.',flush=True)
    print('method seed selection_mse heldout_mse selection_pass verified_success actual_work capped_work',flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        with ZipFile(archive) as z: z.extractall(tmp)
        print('Step 3.4:',flush=True); subprocess.run(args,cwd=tmp,check=True)
    print('Step 3.5:',flush=True); subprocess.run(args,cwd=root,check=True)
    print(f'diagnostic_elapsed_seconds={time.perf_counter()-start:.3f}')

if __name__=='__main__': main()
