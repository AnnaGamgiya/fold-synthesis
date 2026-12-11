"""Development probe: unchanged caps, pure hexify, not the main benchmark."""
import json
from pathlib import Path
import time
import numpy as np
import sympy
import sys
from stage_2.fixtures import cases
from stage_2.model import load_json
from stage_2.baseline import evaluate as naive
from .pipeline_guard import guarded_synthesize
from .development_eval import evaluate


def run():
    root=Path(__file__).parent/'results'
    raw=json.dumps(cases()['hexify'])
    start=time.monotonic()
    r=guarded_synthesize(raw)
    elapsed=time.monotonic()-start
    print('GUARDED',elapsed,r['primary_reason'],r['candidate_counts'],r['groups_examined'],r['budget'],flush=True)
    if r['development_ir'] is not None:
        p=np.vstack([np.random.default_rng(42).uniform(-3,3,(1000,2)),[[0,0],[0,1],[0,-1],[1,0],[-1,0]]])
        a,_=naive(load_json(raw),p)
        b=evaluate(raw,r['certificate'],r['development_ir'],p)
        delta=np.abs(a-b)
        r['numeric_validation']={'points':len(p),'atol':1e-12,'rtol':0,
            'max_abs':float(delta.max()),'passed':bool(np.all(delta<=1e-12)),
            'sign_disagreement_outside_tol':int(np.count_nonzero((np.sign(a)!=np.sign(b)) & (np.abs(a)>1e-12) & (np.abs(b)>1e-12)))}
        np.savetxt(root/'hexify_profile_points.csv',np.column_stack([p,a,b,delta]),delimiter=',',header='x,y,naive,folded,abs_error',comments='')
    (root/'hexify_profile_result.json').write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n')
    summary={k:r[k] for k in ('primary_reason','search_exhausted','groups_examined','candidate_counts','budget','cost_estimate','numeric_validation')}
    summary.update(wall_seconds=elapsed,python=sys.version,sympy=sympy.__version__,numpy=np.__version__,limits={'seconds':60,'memory_bytes':1024**3,'input_bytes':2_000_000})
    (root/'hexify_profile_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__': run()
