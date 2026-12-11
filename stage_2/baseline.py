"""FP64 inverse-map reference, full recursive min, no symmetry or folding."""
from dataclasses import dataclass, asdict
import numpy as np
from .model import Circle, Polygon
from .exact import BudgetError, InputError

MAX_COPIES=4096
MAX_PRIMITIVE_POINT_EVALS=50_000_000

def fp(x):
    a=np.asarray(x,dtype=np.float64)
    if not np.all(np.isfinite(a)): raise InputError('FP64 conversion overflow')
    return a

def points64(points):
    p=fp(points)
    if p.ndim!=2 or p.shape[1]!=2: raise InputError('points must have shape (n,2)')
    return p

@dataclass
class Counters:
    points: int=0
    leaves: int=0
    internal_nodes: int=0
    inverse_maps: int=0
    scale_multiplications: int=0
    primitive_evaluations: int=0
    minimum_comparisons: int=0
    def json(self): return asdict(self)

def prepare(base):
    result=[]
    for prim in base:
        if isinstance(prim,Circle):
            r=float(prim.radius)
            if not np.isfinite(r) or r<=0: raise InputError('radius not representable in FP64')
            result.append(('circle',fp(prim.center).reshape(2),r))
        elif isinstance(prim,Polygon):
            v=fp([list(x) for x in prim.vertices]); e=np.roll(v,-1,axis=0)-v
            den=np.sum(e*e,axis=1)
            if not np.all(np.isfinite(den)) or np.any(den<=0): raise InputError('collapsed/overflowing polygon edge in FP64')
            result.append(('polygon',v,e,den))
        else: raise InputError('unexpected primitive')
    return result

def primitive_field(p,primitive):
    if primitive[0]=='circle':
        _,c,r=primitive; return np.linalg.norm(p-c,axis=1)-r
    _,v,e,den=primitive
    w=p[:,None,:]-v
    t=np.clip(np.sum(w*e,axis=2)/den,0,1)
    d=np.linalg.norm(w-t[:,:,None]*e,axis=2).min(axis=1)
    inside=np.all(e[:,0]*w[:,:,1]-e[:,1]*w[:,:,0]>=0,axis=1)
    return np.where(inside,-d,d)

def evaluate(model,points,*,max_copies=MAX_COPIES,max_work=MAX_PRIMITIVE_POINT_EVALS,batch=2048):
    p=points64(points); k=len(model.maps); L=len(model.base); n=model.depth
    copies=k**n
    if copies>max_copies or len(p)*copies*L>max_work: raise BudgetError('DEPTH_EXCEEDS_BUDGET or primitive-point budget')
    if type(batch) is not int or batch<=0: raise InputError('invalid batch')
    base=prepare(model.base)
    maps=[]
    for t in model.maps:
        inv=t.inverse(); s=float(t.scale)
        if not np.isfinite(s) or s<=0: raise InputError('scale not representable in FP64')
        maps.append((fp(inv.scale*inv.orthogonal),fp(inv.translation).reshape(2),s))
    stats=Counters(points=len(p))
    def visit(q,d):
        m=len(q)
        if d==0:
            stats.leaves+=m; stats.primitive_evaluations+=m*L; stats.minimum_comparisons+=m*(L-1)
            ans=primitive_field(q,base[0])
            for b in base[1:]: np.minimum(ans,primitive_field(q,b),out=ans)
            return ans
        stats.internal_nodes+=m
        ans=None
        for A,b,s in maps:
            stats.inverse_maps+=m; stats.scale_multiplications+=m
            value=s*visit(q@A.T+b,d-1)
            if ans is None: ans=value
            else: np.minimum(ans,value,out=ans); stats.minimum_comparisons+=m
        return ans
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            out=np.concatenate([visit(p[i:i+batch],n) for i in range(0,len(p),batch)]) if len(p) else np.empty(0)
    except FloatingPointError as e: raise InputError('FP64 evaluation overflow') from e
    if not np.all(np.isfinite(out)): raise InputError('nonfinite field')
    return out,stats
