"""Development integration probes, not the predeclared main experiment."""
import json
from pathlib import Path
import numpy as np
from stage_2.fixtures import model,mapping,circle,cases
from stage_2.baseline import evaluate as naive
from stage_2.model import load_json
from .pipeline_guard import guarded_synthesize
from .development_eval import evaluate


def run():
    p=np.vstack([np.random.default_rng(42).uniform(-3,3,(1000,2)),[[0,0],[0,1],[0,-1],[1,0],[-1,0]]])
    cases0={'mirror':model(circle(),[mapping('a','1/2',('1/2',0)),mapping('b','1/2',('-1/2',0))],2),
            **{name:cases()[name] for name in ('serpinski','hexify','unequal_scale')}}
    root=Path(__file__).parent/'results'; summary={}
    for name,obj in cases0.items():
        raw=json.dumps(obj); r=guarded_synthesize(raw)
        if r['development_ir'] is not None:
            a,counts=naive(load_json(raw),p); b=evaluate(raw,r['certificate'],r['development_ir'],p)
            delta=np.abs(a-b); r['numeric_validation']={'points':len(p),'atol':1e-12,'rtol':0,
                'max_abs':float(delta.max()),'passed':bool(np.all(delta<=1e-12)),
                'sign_disagreement_outside_tol':int(np.count_nonzero((np.sign(a)!=np.sign(b)) & (np.abs(a)>1e-12) & (np.abs(b)>1e-12)))}
            np.savetxt(root/f'pipeline_{name}_points.csv',np.column_stack([p,a,b,delta]),delimiter=',',header='x,y,naive,folded,abs_error',comments='')
        (root/f'pipeline_{name}.json').write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n')
        summary[name]={k:r[k] for k in ('primary_reason','search_exhausted','groups_examined','candidate_counts','budget','cost_estimate','numeric_validation')}
        if 'internal_error' in r: summary[name]['internal_error']=r['internal_error']
        print(name,json.dumps(summary[name]),flush=True)
    (root/'pipeline_summary.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__': run()
