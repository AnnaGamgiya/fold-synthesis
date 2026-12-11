"""Production integration, using original corpora and predeclared development fixtures.
Timing includes a guarded synthesis subprocess, not geometry evaluation.
"""
import csv,json,sys,time,resource,subprocess,os,platform,hashlib
from pathlib import Path
from dataclasses import asdict,replace
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from .production import compile_source,render_report
from .validator import Policy,validate
from .resource_guard import Limits
from .cost import Weights
from .development_eval import evaluate
from .integration_fixtures import all_cases
from stage_2.model import load_json
from stage_2.baseline import evaluate as naive
from stage_3.source_ast import load,evaluate as source_naive

ROOT=Path(__file__).parent; OUT=ROOT/'results'/'final_matrix'

def points(c):
    if c['corpus'] in ('stage2','stage3'):
        s2=c['corpus']=='stage2';f=ROOT.parent/('stage_2/results/calibration_points.csv' if s2 else 'stage_3/results/source_field_points.csv')
        with f.open() as handle:
            rows=[r for r in csv.DictReader(handle) if int(r['depth'])==c['depth'] and (not s2 or r['case']==c['case'])]
        if not rows:raise RuntimeError('missing frozen corpus')
        return np.array([[float(r['x']),float(r['y'])] for r in rows]),np.array([float(r['baseline' if s2 else 'source_naive']) for r in rows])
    p=np.random.default_rng(42).uniform(-3,3,(1000,2));theta=np.arange(24)*np.pi/12
    axes=np.array([(r*np.cos(t),r*np.sin(t)) for t in theta for r in np.linspace(0,2,11)])
    return np.vstack([p,axes,axes+[1e-8,-1e-8],axes+[-1e-8,1e-8],[[0,0],[1,1],[0,8/15],[0,1/3],[3,0],[0,1],[-1,0]]]),None

def run_case(c):
    raw=c['source']; d=OUT/c['id'];d.mkdir(parents=True,exist_ok=True);(d/'original.json').write_text(raw)
    t=time.monotonic();r=compile_source(raw);elapsed=time.monotonic()-t
    rss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss # fresh case process, only guarded worker so far
    optimized=r['status']=='optimized'; pcount=0; err=None; sign_count=None; saved_err=None; scaled_err=None; problem=None
    if optimized:
        try:
            assert r['production_release'] and r['search_exhausted'] and json.loads(r['output_source'])==r['optimized_ast']
            assert r['cost_estimate']['folded']<r['cost_estimate']['naive']
            assert validate(raw,json.dumps(r['certificate'])).valid
            p,saved=points(c);pcount=len(p);obj=json.loads(raw);ir=json.loads(r['output_source'])
            if obj.get('schema')=='stage3_source_v1':
                ast=load(d/'original.json');a=np.concatenate([source_naive(ast,p[i:i+1000]) for i in range(0,len(p),1000)])
                scaled_err=float(np.max(np.abs(a*float(ast.output_scale)-evaluate(raw,r['certificate'],ir,p,scaled=True))))
            else:a=naive(load_json(raw),p)[0]
            b=evaluate(raw,r['certificate'],ir,p);e=np.abs(a-b);err=float(e.max())
            sign_count=int(np.count_nonzero(((a<0)!=(b<0)) & (np.maximum(np.abs(a),np.abs(b))>1e-12)))
            saved_err=None if saved is None else float(np.max(np.abs(saved-b)))
            np.savetxt(d/'points.csv',np.column_stack([p,a,b,e] if saved is None else [p,a,b,e,saved]),delimiter=',',header='x,y,naive,optimized,abs_error'+('' if saved is None else ',saved_naive'),comments='')
            assert err<=1e-12 and sign_count==0 and (saved_err is None or saved_err<=1e-12) and (scaled_err is None or scaled_err<=1e-12)
        except Exception as e:problem=type(e).__name__+': '+str(e)
    else:
        if r['output_source']!=raw or r['production_release'] or r['optimized_ast'] is not None:problem='fallback altered source'
    expected=(optimized if c['expect']=='optimized' else not optimized if c['expect']=='unchanged' else True)
    if r['primary_reason'] in ('INTERNAL_ERROR','CERTIFICATE_INVALID','RESOURCE_WORKER_FAILED'):
        problem=problem or ('unexpected internal failure: '+str(r.get('internal_error',r['primary_reason'])))
    row=dict(id=c['id'],origin=c['origin'],corpus=c['corpus'],expect=c['expect'],status=r['status'],reason=r['primary_reason'],expected=expected,problem=problem,wall_s=elapsed,peak_child_rss_kib=rss,points=pcount,max_abs=err,max_saved_abs=saved_err,max_scaled_abs=scaled_err,sign_disagreement=sign_count,work=r['budget']['used'] if r['search_exhausted'] or optimized else None,groups=r['groups_examined'],certificates=r['candidate_counts'].get('certificates',0),search_exhausted=r['search_exhausted'],cost=r['cost_estimate'],cert_bytes=len(json.dumps(r['certificate']).encode()) if r['certificate'] else 0)
    r['numeric_validation']=dict(points=pcount,max_abs=err,max_saved_abs=saved_err,max_scaled_abs=scaled_err,sign_disagreement=sign_count,atol=1e-12,rtol=0) if optimized else None
    (d/'output.json').write_text(r['output_source']);(d/'report.json').write_text(json.dumps(r,indent=2,allow_nan=False));(d/'report.md').write_text(render_report(r));(d/'summary.json').write_text(json.dumps(row,indent=2,allow_nan=False));print(json.dumps(row,allow_nan=False),flush=True)

def main():
    if len(sys.argv)>1:
        manifest=json.loads((OUT/'manifest.json').read_text());run_case(next(c for c in manifest['cases'] if c['id']==sys.argv[1]));return
    OUT.mkdir(parents=True,exist_ok=True); cases=all_cases()
    manifest=dict(scope='Stage 4 development integration; not Stage 6/7 or holdout H',policy=asdict(Policy()),limits=asdict(Limits()),weights=asdict(Weights()),python=sys.version,platform=platform.platform(),numpy=np.__version__,parallel_cases=3,point_seed=42,atol=1e-12,rtol=0,cases=cases)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2));(OUT/'manifest.sha256').write_text(hashlib.sha256((OUT/'manifest.json').read_bytes()).hexdigest()+'\n')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def run(c):
        p=subprocess.run([sys.executable,'-m','stage_4.final_matrix',c['id']],capture_output=True,text=True,env=env,timeout=150)
        d=OUT/c['id'];d.mkdir(exist_ok=True);(d/'execution.log').write_text(p.stdout+p.stderr)
        if p.returncode: return dict(id=c['id'],problem='case subprocess exit '+str(p.returncode),expected=False)
        return json.loads((d/'summary.json').read_text())
    rows=[]
    with ThreadPoolExecutor(max_workers=3) as ex:
        fs={ex.submit(run,c):c['id'] for c in cases}
        for f in as_completed(fs):
            try:r=f.result()
            except Exception as e:r=dict(id=fs[f],problem=type(e).__name__+': '+str(e),expected=False)
            rows.append(r);print(json.dumps(r,allow_nan=False),flush=True)
            (OUT/'summary.json').write_text(json.dumps(sorted(rows,key=lambda x:x['id']),indent=2,allow_nan=False))
    print('cases',len(rows),'optimized',sum(r.get('status')=='optimized' for r in rows),'expectation_failures',sum(not r.get('expected') for r in rows),'problems',sum(bool(r.get('problem')) for r in rows),'compared_points',sum(r.get('points',0) for r in rows),flush=True)

if __name__=='__main__':main()
