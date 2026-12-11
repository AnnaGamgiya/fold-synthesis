"""Reproduce the local Stage 3 AST/shared-path comparisons from saved points."""
import csv,json
from pathlib import Path
from dataclasses import replace
import numpy as np
from .source_ast import load,evaluate
from .source_shared import evaluate as shared
from .source_field import naive_layer
from .snowflake import contour_sdf,koch_contour

def run():
    p=Path(__file__).with_name('results'); rows=[]; ast=load()
    for d in range(5):
        with (p/'source_field_points.csv').open() as f:
            a=np.array([[float(r[k]) for k in ('x','y','source_naive')] for r in csv.DictReader(f) if int(r['depth'])==d])
        x=a[:,:2]; y=a[:,2]; z=shared(x,d)
        z2=np.concatenate([evaluate(replace(ast,depth=d),x[i:i+2048]) for i in range(0,len(x),2048)])
        points=np.array([[0.,0.],[1.,1.]])
        rows.append({'depth':d,'points':len(x),'max_shared_vs_saved':float(np.max(abs(z-y))),'max_ast_vs_saved':float(np.max(abs(z2-y))),'max_ast_vs_shared':float(np.max(abs(z2-z))),'center_layer':None if d==0 else float(naive_layer(points[:1],d)[0]),'accumulated_at_control_points':shared(points,d).tolist(),'true_sdf_at_control_points':contour_sdf(points,koch_contour(d)).tolist()})
        print(json.dumps(rows[-1]),flush=True)
    (p/'source_proof_summary.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__': run()
