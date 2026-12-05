"""Post-benchmark diagnostic on the exact same task/seed manifest.
Old engine must be extracted from the immutable Step 3.3 archive; not tuning.
Usage: python run_step3_4_lotka_diagnostic.py /path/to/selc_step3_3.zip
"""
import json, subprocess, sys, tempfile, zipfile
from pathlib import Path
from statistics import mean
from selc.testbeds import Task
from selc.discoverer import run_task
CODE='''import json
from selc.testbeds import Task
from selc.discoverer import run_task
out=[]
for j in range(4):
    r=run_task(Task('lotka',23000+j),2900+j,work_limit=100000,attempt_limit=96)
    out.append(dict(seed=23000+j,success=r.success,selection_error=r.error,heldout_error=r.heldout_error,actual_work=r.actual_work))
print(json.dumps(out))
'''
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:
        with zipfile.ZipFile(sys.argv[1]) as z:
            for p in ('selc/foundation.py','selc/causal.py','selc/testbeds.py','selc/discoverer.py'):
                z.extract(p,d)
        old=json.loads(subprocess.check_output([sys.executable,'-c',CODE],cwd=d,text=True))
    new=[]
    for j in range(4):
        r=run_task(Task('lotka',23000+j),2900+j,work_limit=100000,attempt_limit=96)
        new.append(dict(seed=23000+j,success=r.success,selection_error=r.error,heldout_error=r.heldout_error,actual_work=r.actual_work))
    print('Matched post-benchmark diagnostic; same four tasks, no tuning or feedback.')
    for a,b in zip(old,new): print('old:',a,'new:',b)
    x,y=mean(r['selection_error'] for r in old),mean(r['selection_error'] for r in new)
    print('mean selected trajectory MSE:',x,y,'relative reduction:',1-y/x)
    print('heldout success:',sum(r['success'] for r in old),sum(r['success'] for r in new))
