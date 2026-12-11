"""Independent mathematical translation of the decoded user-supplied final model.
Assume ordinary Halfspace min/max CSG, Euclidean unit circle and degree rotation.
Not a Halfspace runtime execution, not a production AST or general synthesis rule.
"""
import numpy as np
from stage_2.baseline import points64, MAX_COPIES, MAX_PRIMITIVE_POINT_EVALS
from stage_2.exact import BudgetError, InputError
from .snowflake import manual_fold, count, koch_contour, contour_sdf
S3=np.sqrt(3.)
N=np.array([[0.,-1.],[S3/2,.5],[-S3/2,.5]])
MAPS=((-1,0,2),(1,0,2),(-1,S3,-1),(-1,-S3,-1),(1,-S3,-1),(1,S3,-1))

def triangle(p):
    return np.maximum((p@N.T-.5).max(axis=1),np.hypot(p[:,0],p[:,1])-1)

def seed_star(p):
    return np.minimum(triangle(p),triangle(p*[1,-1]))

def naive_layer(p,n):
    if n==0: return triangle(p)
    x,y=(3*p).T
    out=np.full(len(p),np.inf)
    for sy,dx,dy in MAPS:
        np.minimum(out,naive_layer(np.column_stack((x+dx,sy*y+dy)),n-1)/3,out=out)
    return out

def folded_layer(p,n):
    q=p.copy()
    for _ in range(n): q=3*manual_fold(q)-[0,2]
    return triangle(q*[1,-1])/3**n

def compare(points,depth):
    p=points64(points); nodes=count(depth)
    if nodes>MAX_COPIES or len(p)*(nodes+1)*4>MAX_PRIMITIVE_POINT_EVALS:
        raise BudgetError('source comparison budget')
    a=seed_star(p); b=a.copy(); errors=[]
    for j in range(1,depth+1):
        u=naive_layer(p,j);v=folded_layer(p,j)
        errors.append(float(np.max(np.abs(u-v))))
        np.minimum(a,u,out=a);np.minimum(b,v,out=b)
    return a,b,errors

if __name__=='__main__':
    import json, csv, hashlib
    from pathlib import Path
    from .checks import points, maxerr, sign_diff
    out=Path(__file__).with_name('results'); rows=[]
    csvpath=out/'source_field_points.csv'
    with csvpath.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['depth','i','x','y','source_naive','source_folded','contour_sdf'])
        for n in range(5):
            p=points(n)
            # Keep per-call work guard unchanged; split the same point set in batches.
            batches=[compare(p[i:i+2048],n) for i in range(0,len(p),2048)]
            a=np.concatenate([x[0] for x in batches]); b=np.concatenate([x[1] for x in batches])
            e=[max(x[2][j] for x in batches) for j in range(n)]
            d=contour_sdf(p,koch_contour(n))
            assert maxerr(a,b)<1e-12 and max(e,default=0)<1e-12 and sign_diff(a,d)==0
            assert np.all(a[d>1e-12]>0) and np.all(a[d<-1e-12]<0)
            assert maxerr(a[np.abs(d)<=1e-12],d[np.abs(d)<=1e-12])<1e-12
            c={'depth':n,'points':len(p),'layer_errors':e,'max_field_error':maxerr(a,b),'max_true_sdf_error':maxerr(b,d),'max_outside_sdf_error':maxerr(b[d>1e-12],d[d>1e-12]),'center_field':float(a[-3]),'center_true_sdf':float(d[-3]),'sign_disagreements':sign_diff(a,d)}
            print(json.dumps(c),flush=True);rows.append(c)
            w.writerows((n,i,*xy,aa,bb,dd) for i,(xy,aa,bb,dd) in enumerate(zip(p,a,b,d)))
    res={'status':'source extracted; mathematical translation, runtime not verified','seed':42,'source_sha256':hashlib.sha256((Path(__file__).with_name('sources')/'keeter_final_user_link.json').read_bytes()).hexdigest(),'points':sum(r['points'] for r in rows),'csv_sha256':hashlib.sha256(csvpath.read_bytes()).hexdigest(),'cases':rows}
    (out/'source_field_summary.json').write_text(json.dumps(res,indent=2)+'\n')
