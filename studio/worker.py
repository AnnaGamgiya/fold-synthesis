"""Local editor adapter; never modifies the certified compiler."""
import base64, json, math, sys, time
from dataclasses import replace
import numpy as np
import sympy as sp
from stage_2.model import load_json, Circle
from stage_2.baseline import evaluate as naive
from stage_2.exact import NumberReader, BudgetError
from stage_3.source_ast import evaluate as prefix_naive, leaf_count
from stage_4.source_validator import parse
from stage_4.validator import Policy, validate, digest
from stage_4.production import compile_source
from stage_4.development_eval import evaluate
from stage_4.orchestrator import _ir
from stage_4.source_ir import source_ir
from stage_5.codegen import shader, MAX_BASELINE_LEAVES


def geometry(ast):
    leaves=[]
    for p in ast.base:
        if isinstance(p,Circle): leaves.append({'type':'circle','center':np.array(p.center,float).reshape(2),'radius':float(p.radius)})
        else: leaves.append({'type':'polygon','vertices':np.array([list(v) for v in p.vertices],float)})
    maps=[(float(t.scale),np.array(t.orthogonal,float),np.array(t.translation,float).reshape(2)) for t in ast.maps]
    def move(p,s,A,b):
        if p['type']=='circle': return dict(type='circle',center=s*A@p['center']+b,radius=s*p['radius'])
        return dict(type='polygon',vertices=s*p['vertices']@A.T+b)
    def bounds(p):
        if p['type']=='circle':return p['center']-p['radius'],p['center']+p['radius']
        return p['vertices'].min(0),p['vertices'].max(0)
    lo=np.min([bounds(p)[0] for p in leaves],axis=0);hi=np.max([bounds(p)[1] for p in leaves],axis=0)
    for _ in range(ast.depth):
        corners=np.array([[x,y] for x in (lo[0],hi[0]) for y in (lo[1],hi[1])]); boxes=[s*corners@A.T+b for s,A,b in maps];lo=np.min(boxes,axis=(0,1));hi=np.max(boxes,axis=(0,1))
    if len(leaves)*len(maps)**ast.depth<=256:
        for _ in range(ast.depth): leaves=[move(p,s,A,b) for s,A,b in maps for p in leaves]
    else: leaves=[]
    return [dict((k,v.tolist() if isinstance(v,np.ndarray) else v) for k,v in p.items()) for p in leaves],(lo+hi)/2,max(float(np.max(hi-lo))*.62,.000001)


def numeric_trace(ir,prefix):
    r=NumberReader()
    def arr(a):return [float(r.read(x)) for x in a]
    def mat(a):return np.array([arr(row) for row in a])
    center=[0,0] if prefix else arr(ir['center']); folds=[]
    for f in ir['reflections']:
        M=sp.Matrix([[r.read(x) for x in row] for row in f['matrix']]); A=M if prefix else M[:2,:2]; D=sp.eye(2)-A; n=next(D[:,i] for i in range(2) if D[:,i]!=sp.zeros(2,1)); folds.append(dict(A=np.array(A,float).tolist(),b=[0,0] if prefix else np.array(M[:2,2],float).reshape(2).tolist(),normal=np.array(n,float).reshape(2).tolist(),side=f['side']))
    return dict(center=center,folds=folds,inverse=dict(A=mat(ir['inverse']['matrix']).tolist(),b=arr(ir['inverse']['translation'])),depth=ir['depth'],scale=float(r.read(ir['scale'])))


def run(req):
    source=req['source']; obj=json.loads(source); prefix=obj.get('schema')=='stage3_source_v1'; policy=Policy(); action=req['action']; report=None; ir=None; cert=None
    if action=='compile':
        t=time.perf_counter();report=compile_source(source); elapsed=time.perf_counter()-t
        if report['status']=='optimized':
            cert=report['certificate'];ir=report['optimized_ast']
        if report['status']=='error' or report['primary_reason'] in ('RESOURCE_WORKER_FAILED','RESOURCE_GUARD_UNAVAILABLE','SEARCH_BUDGET_EXCEEDED: WALL_TIME'):
            return dict(report=report,elapsed=elapsed,source=source,error='Компилятор не выпустил результат: '+str(report['primary_reason']))
    else:
        elapsed=None
        if action=='render' and req.get('certificate') is not None:
            cert=req['certificate'];ir=req['ir']
    ast=parse(source,policy) if prefix else load_json(source)
    k=len(ast.maps);n=ast.depth
    copies=sum(k**j for j in range(1,n+1)) if prefix else k**n
    work=leaf_count(ast.seed)+copies*leaf_count(ast.layer_zero) if prefix else copies*len(ast.base)
    if prefix: outlines=[];base_outlines=[];center=np.array([0.,0.]);half=1.5
    else:
        outlines,center,half=geometry(ast);base_outlines,_,_=geometry(replace(ast,depth=0))
    if req.get('view'):
        view=req['view'];center=np.array(view['center'],float);half=float(view['half'])
        if center.shape!=(2,) or not np.all(np.isfinite(center)) or not 1e-12<=half<=1e9:raise ValueError('Некорректная область просмотра')
    can_base=(copies+2<=4096 if prefix else copies<=4096) and work<=8_000_000//(32**2)
    res=min(384,max(32,int(math.sqrt(8_000_000/max(work,1))))) if can_base else 384
    x=(np.arange(res)+.5)*2*half/res-half;xx,yy=np.meshgrid(center[0]+x,center[1]-x);pts=np.column_stack([xx.ravel(),yy.ravel()]);out=dict(source=source,report=report,elapsed=elapsed,view=dict(center=center.tolist(),half=half),resolution=res,outlines=outlines,base_outlines=base_outlines,copies=str(copies),primitive_count=None if prefix else len(ast.base),prefix=prefix,shaders={},shader_errors={},masks={},trace=None)
    def put(name,v):out['masks'][name]=base64.b64encode(np.packbits(v<=0).tobytes()).decode()
    a=b=None
    if can_base:
        a=prefix_naive(ast,pts,scaled=True) if prefix else naive(ast,pts)[0];put('baseline',a)
    if action=='compile':
        try:out['shaders']['baseline']=shader(ast,None,prefix,False)
        except Exception as e:out['shader_errors']['baseline']=str(e)
    if ir is not None:
        verdict=validate(source,json.dumps(cert),policy);expected=source_ir(ast,source,cert) if prefix else _ir(ast,cert)
        if not verdict.valid or verdict.certificate_hash!=digest(cert) or ir!=expected:raise ValueError('Повторная проверка сертификата/IR не пройдена')
        b=evaluate(source,cert,ir,pts,scaled=True);put('folded',b)
        out['trace']=numeric_trace(ir,prefix)
        if not prefix:
            out['trace']['levels']={str(j):geometry(replace(ast,depth=j))[0] for j in range(n+1) if len(ast.base)*k**j<=256}
        try:out['shaders']['folded']=shader(ast,ir,prefix,True)
        except Exception as e:out['shader_errors']['folded']=str(e)
    if a is not None and b is not None:
        d=np.abs(a-b);out['comparison']=dict(points=len(a),max_abs=float(d.max()),outside_atol=int(np.count_nonzero(d>1e-12)),mask_difference=int(np.count_nonzero((a<=0)!=(b<=0))))
    else:out['comparison']=None
    return out

if __name__=='__main__':
    import resource
    cap=1024**3; _,hard=resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS,(min(cap,hard) if hard!=resource.RLIM_INFINITY else cap,hard))
    try: print(json.dumps(run(json.load(sys.stdin)),allow_nan=False))
    except Exception as e:print(json.dumps({'error':f'{type(e).__name__}: {e}'},ensure_ascii=False))
