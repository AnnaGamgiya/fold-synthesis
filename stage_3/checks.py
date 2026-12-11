"""Reproducible Stage 3 preliminary reconstruction checks, not Stage 7."""
import csv, json, hashlib
from pathlib import Path
from dataclasses import replace
import numpy as np
from .snowflake import *
from .exact_conditions import verify

OUT=Path(__file__).with_name('results')
TOL=1e-12

def points(depth):
    random=np.random.default_rng(42).uniform(-1.5,1.5,(3000,2))
    angle=np.arange(6)*np.pi/3; rays=np.column_stack((np.cos(angle),np.sin(angle)))
    axes=(np.linspace(0,1.5,51)[:,None,None]*rays[None,:,:]).reshape(-1,2)
    v=koch_contour(depth); mid=(v+np.roll(v,-1,axis=0))/2
    return np.vstack((random,axes,axes+[1e-8,-1e-8],axes+[-1e-8,1e-8],v,mid,[[0,0],[0,.6],[-5/9,1/3]]))

def maxerr(a,b): return float(np.max(np.abs(a-b)))
def sign_diff(a,b): return int(np.count_nonzero(((a<0)!=(b<0)) & (np.abs(a)>TOL) & (np.abs(b)>TOL)))

def run():
    OUT.mkdir(exist_ok=True)
    proof=verify(); rows=[]; m=model()
    with (OUT/'points.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['depth','i','x','y','full_baseline','manual_fold','stage2_layer_min','classical_contour_sdf','stage2_forward_min','stage2_boundary_sdf'])
        for n in range(5):
            p=points(n); a=full_baseline(m,p,n); b=full_folded(m,p,n); c=layer_reference(m,p,n); d=contour_sdf(p,koch_contour(n))
            assert maxerr(a,b)<TOL and maxerr(a,c)<TOL and sign_diff(a,b)==0
            assert sign_diff(a,d)==0
            # Distinct geometry guarantees: detect missed interior/exterior points and false zeros.
            assert np.all(a[d>TOL]>0) and np.all(a[d<-TOL]<0)
            boundary_mask=np.abs(d)<=TOL
            assert np.max(np.abs(a[boundary_mask]))<TOL
            ext=d>TOL; assert maxerr(a[ext],d[ext])<TOL
            e=g=None; pieces=None
            if count(n)*len(m.base)<=geometry.MAX_SHAPES:
                fm=direct_expanded_model(m,n)
                e=geometry.expanded_min(fm,p); bb=geometry.boundary(fm); g=bb.sdf(p); pieces=len(bb.pieces)
                assert maxerr(a,e)<TOL and maxerr(d,g)<TOL
            # All vertices and edge midpoints deliberately appended.
            vertices=3*4**(n+1); start=3918
            row={'depth':n,'classical_iteration':n+1,'points':len(p),'triangle_copies':count(n)*len(m.base),'baseline_star_evals_per_point':count(n),'manual_star_evals_per_point':n+1,
                 'contour_edges':vertices,'max_field_error':maxerr(a,b),'max_layer_error':maxerr(a,c),'field_sign_disagreement':sign_diff(a,b),'contour_sign_disagreement':sign_diff(a,d),
                 'max_boundary_field_abs':float(np.max(np.abs(a[start:start+2*vertices]))),'max_outside_sdf_error':maxerr(a[ext],d[ext]),'max_true_sdf_error':maxerr(a,d),
                 'stage2_forward_error':None if e is None else maxerr(a,e),'stage2_boundary_error':None if g is None else maxerr(d,g),'stage2_pieces':pieces,
                 'stage2_geometry_status':'checked' if e is not None else 'budget_not_run'}
            rows.append(row); print(json.dumps(row),flush=True)
            for i,(xy,aa,bb,cc,dd) in enumerate(zip(p,a,b,c,d)):
                writer.writerow([n,i,*xy,aa,bb,cc,dd,'' if e is None else e[i],'' if g is None else g[i]])
    # A true SDF for central star is insufficient to fix min on recursive overlaps.
    p=np.array([[0,0],[0,3/5],[-5/9,1/3]])
    v=koch_contour(0); true0=contour_sdf(p,v)
    exactbase_min=np.minimum(true0,contour_sdf(3*manual_fold(p)-[0,2],v)/3)
    true1=contour_sdf(p,koch_contour(1)); assert abs(exactbase_min[1]-true1[1])>1e-3
    # Infinite gap field has the same value at points separated by a lattice period.
    q=np.array([[0,1/2],[20/SQRT3,1/2]])
    rep=periodic_gaps(q); assert maxerr(rep[:1],rep[1:])<TOL and np.all(rep<0)
    result={'status':'PARTIAL_SOURCE_MODEL_UNAVAILABLE','seed':42,'tolerance':TOL,'proof_conditions':proof,'cases':rows,
            'total_points':sum(r['points'] for r in rows),'exact_base_control':[{'point':xy.tolist(),'min_of_exact_star_sdfs':float(a),'contour_sdf_n1':float(b)} for xy,a,b in zip(p,exactbase_min,true1)],
            'unclipped_periodic_control':{'points':q.tolist(),'field':rep.tolist()},'csv_sha256':hashlib.sha256((OUT/'points.csv').read_bytes()).hexdigest()}
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: reconstructed central-star recurrence; original final Halfspace model not available.')
    print('points:',result['total_points'],'max field error:',max(r['max_field_error'] for r in rows))

if __name__=='__main__': run()
