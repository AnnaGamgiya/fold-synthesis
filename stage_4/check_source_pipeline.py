"""Reproducible Stage 4 source rule probe; uses unchanged Stage 3 point corpus."""
import csv,json,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from stage_3.source_ast import FIXTURE,load,evaluate as naive,prepare
from stage_4.pipeline_guard import guarded_synthesize
from stage_4.development_eval import evaluate
from stage_4.resource_guard import Limits,guarded_validate
from stage_4.validator import Policy
from dataclasses import asdict

ROOT=Path(__file__).parent

def main():
    groups=defaultdict(list)
    with (ROOT.parent/'stage_3/results/source_field_points.csv').open() as f:
        for row in csv.DictReader(f):groups[int(row['depth'])].append(row)
    output=ROOT/'results';raw=json.loads(FIXTURE.read_text());summary=[]
    with (output/'source_pipeline_points.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['depth','i','x','y','saved_naive','fresh_naive','candidate','abs_error_saved','abs_error_fresh','scaled_abs_error'])
        for depth,rows in sorted(groups.items()):
            obj=dict(raw,depth=depth);source=json.dumps(obj,sort_keys=True)
            p=np.array([[float(r['x']),float(r['y'])] for r in rows]);saved=np.array([float(r['source_naive']) for r in rows]);
            t=time.monotonic();result=guarded_synthesize(source);elapsed=time.monotonic()-t
            from dataclasses import replace
            ast=replace(load(),depth=depth)
            # Keep Stage 3 baseline per-call budget intact: batch the same
            # ordered points, including the 10065-point depth-4 corpus.
            a=np.concatenate([naive(ast,p[i:i+1000]) for i in range(0,len(p),1000)])
            scaled_naive=a*float(ast.output_scale)
            if depth==0:
                assert result['primary_reason']=='NO_BENEFIT' and not result['development_ir'];b=prepare(ast.seed)(p);scaled=b*float(ast.output_scale);kind='unchanged seed'
            else:
                assert result['primary_reason']=='DEVELOPMENT_IR_ONLY' and result['search_exhausted'],result
                assert guarded_validate(source,json.dumps(result['certificate'])).valid
                b=evaluate(source,result['certificate'],result['development_ir'],p)
                scaled=evaluate(source,result['certificate'],result['development_ir'],p,scaled=True);kind='certified IR'
            e=np.abs(b-saved);ef=np.abs(b-a);es=np.abs(scaled-scaled_naive)
            signs=int(np.count_nonzero(((b>0)!=(saved>0)) & (np.abs(b)>1e-12) & (np.abs(saved)>1e-12)))
            assert max(e.max(),ef.max(),es.max())<=1e-12 and signs==0
            for row,sv,av,bv,err,errf,errs in zip(rows,saved,a,b,e,ef,es):writer.writerow([depth,row['i'],row['x'],row['y'],sv,av,bv,err,errf,errs])
            result['numeric_validation']=dict(points=len(p),max_abs_saved=float(e.max()),max_abs_fresh=float(ef.max()),max_abs_scaled=float(es.max()),sign_disagreements=signs,atol=1e-12,rtol=0)
            (output/f'source_pipeline_depth_{depth}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
            report=dict(depth=depth,kind=kind,seconds=elapsed,groups=result['groups_examined'],certificates=result['candidate_counts'].get('certificates',0),work=result['budget']['used'],cost=result['cost_estimate'],**result['numeric_validation']);summary.append(report);print(json.dumps(report),flush=True)
    assert sum(r['points'] for r in summary)==27789
    (output/'source_pipeline_summary.json').write_text(json.dumps(dict(policy=asdict(Policy()),limits=asdict(Limits()),rows=summary),indent=2,allow_nan=False))

if __name__=='__main__':main()
