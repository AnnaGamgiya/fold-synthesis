"""Preliminary Stage 2 calibration; not the main experimental matrix."""
from pathlib import Path
from dataclasses import replace
import csv,json,sys,platform
import numpy as np
import sympy as sp
from .fixtures import cases
from .model import Parser
from .baseline import evaluate
from .geometry import boundary,expanded_min

ROOT=Path(__file__).resolve().parent
SEED=42
ATOL=1e-12
COMMON=[[0,0],[1,0],[-1,0],[0,1],[0,-1],[.5,.5],[1,1],[1,.5],[1,0.0]]
SPECIAL={'overlapping_disks':[[0,np.sqrt(3)/2],[0,-np.sqrt(3)/2],[0,.1]],'shared_edge':[[1,.5],[1,0],[1,1]],'mixed':[[1,.5],[1.5,.5]],'touching_disks':[[0,0],[0,1e-8]]}

def main():
    out=ROOT/'results'; out.mkdir(exist_ok=True)
    models=ROOT/'examples'; models.mkdir(exist_ok=True)
    rand=np.random.default_rng(SEED).uniform(-2,2,(3000,2))
    fields=['case','depth','index','x','y','baseline','expanded_min','geometry_sdf']
    summary=[]
    with (out/'calibration_points.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.writer(file); writer.writerow(fields)
        for name,raw in cases().items():
            depths=range(4) if name in ('unequal_scale','serpinski','hexify') else [raw['depth']]
            for n in depths:
                cfg={**raw,'depth':n}; (models/f'{name}_n{n}.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
                m=Parser().parse(cfg); p=np.vstack([rand,COMMON,*([SPECIAL[name]] if name in SPECIAL else [])])
                a,c=evaluate(m,p); direct=expanded_min(m,p); b=boundary(m); true=b.sdf(p)
                err=np.abs(a-direct); diff=np.abs(a-true)
                sign_disagreement=int(np.sum(((a<0)!=(direct<0)) & (np.maximum(np.abs(a),np.abs(direct))>ATOL)))
                if err.max()>ATOL or sign_disagreement: raise AssertionError((name,n,err.max(),sign_disagreement))
                writer.writerows((name,n,i,*map(float,q),float(x),float(y),float(z)) for i,(q,x,y,z) in enumerate(zip(p,a,direct,true)))
                result={'case':name,'depth':n,'points':len(p),'source_hash':m.digest(),'expanded_shapes':len(b.shapes),'boundary_pieces':len(b.pieces),'geometry_epsilon':b.epsilon,'max_direct_error':float(err.max()),'mean_direct_error':float(err.mean()),'sign_disagreement':sign_disagreement,'max_min_vs_geometry_error':float(diff.max()),'mean_min_vs_geometry_error':float(diff.mean()),'min_vs_geometry_above_1e-10':int(np.sum(diff>1e-10)),'counts':c.json()}
                summary.append(result)
                print(f'{name:20} N={n} points={len(p)} shapes={len(b.shapes):3} boundary={len(b.pieces):3} direct={err.max():.3e} min_vs_geometry={diff.max():.6g} sign={sign_disagreement}')
    (out/'calibration_summary.json').write_text(json.dumps({'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'sympy':sp.__version__,'seed':SEED,'random_distribution':'uniform [-2,2]^2','random_points':3000,'direct_atol':ATOL,'cases':summary},indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('configurations=',len(summary),' comparisons=',sum(x['points'] for x in summary),' max_direct_error=',max(x['max_direct_error'] for x in summary),' sign_disagreements=',sum(x['sign_disagreement'] for x in summary))

if __name__=='__main__': main()
