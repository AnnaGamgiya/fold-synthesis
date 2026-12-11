"""Stage 3 independent reconstruction, NOT the inaccessible final Halfspace script.
Full geometry with a central hexagram at each level. The public hexify maps
are reused from Stage 2. No compiler/synthesis or changes to Stage 2.
"""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
from stage_2 import baseline, geometry
from stage_2.model import load_json, Polygon
from stage_2.exact import BudgetError, InputError

SQRT3=np.sqrt(3.)
NORMALS=np.array([[-SQRT3/2,-.5],[SQRT3/2,-.5],[-SQRT3/2,-.5]])


def model():
    return load_json(Path(__file__).with_name('star_hexify.json').read_text())


def count(depth):
    if type(depth) is not int or depth<0 or depth>64: raise InputError('invalid depth')
    return (6**(depth+1)-1)//5


def full_baseline(m, points, depth):
    """B at each node, plus six scaled children. No fold or pruning."""
    p=baseline.points64(points); nodes=count(depth)
    if nodes>baseline.MAX_COPIES or len(p)*nodes*len(m.base)>baseline.MAX_PRIMITIVE_POINT_EVALS:
        raise BudgetError('full-star reference budget')
    base=baseline.prepare(m.base)
    maps=[]
    for t in m.maps:
        inv=t.inverse()
        maps.append((baseline.fp(inv.scale*inv.orthogonal),baseline.fp(inv.translation).reshape(2),float(t.scale)))
    def visit(q,n):
        out=baseline.primitive_field(q,base[0])
        for b in base[1:]: np.minimum(out,baseline.primitive_field(q,b),out=out)
        if n:
            for A,b,s in maps: np.minimum(out,s*visit(q@A.T+b,n-1),out=out)
        return out
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        return np.concatenate([visit(p[i:i+2048],depth) for i in range(0,len(p),2048)]) if len(p) else np.empty(0)


def manual_fold(p):
    q=p.copy()
    for n in NORMALS: q-=2*np.maximum(q@n,0)[:,None]*n
    return q


def full_folded(m,points,depth):
    """Evaluate each retained central B; exactly one child per level."""
    count(depth); q=baseline.points64(points).copy()
    base=baseline.prepare(m.base); out=np.full(len(q),np.inf); scale=1.
    for j in range(depth+1):
        d=baseline.primitive_field(q,base[0])
        for b in base[1:]: np.minimum(d,baseline.primitive_field(q,b),out=d)
        np.minimum(out,scale*d,out=out)
        if j<depth:
            q=3*manual_fold(q)-[0,2]; scale/=3
    return out


def layer_reference(m,points,depth):
    """Distribute min over positive similarity; use unchanged Stage 2 evaluator."""
    count(depth); p=baseline.points64(points)
    if count(depth)>baseline.MAX_COPIES or len(p)*count(depth)*len(m.base)>baseline.MAX_PRIMITIVE_POINT_EVALS:
        raise BudgetError('full-star reference budget')
    out=np.full(len(p),np.inf)
    for j in range(depth+1):
        d,_=baseline.evaluate(replace(m,depth=j),p)
        np.minimum(out,d,out=out)
    return out


def direct_expanded_model(m,depth):
    """Flatten all layers with exact forward maps, with Stage 2 geometry cap."""
    if count(depth)*len(m.base)>geometry.MAX_SHAPES: raise BudgetError('full-star geometry shape limit')
    prims=[]
    for j in range(depth+1):
        for shape in geometry.exact_expansion(replace(m,depth=j)):
            if shape[0]!='p': raise InputError('expected triangle')
            prims.append(Polygon(shape[1]))
    return replace(m,base=tuple(prims),depth=0,raw_base_count=len(prims))


def koch_contour(depth):
    """Independent classical four-segment rule, from the original triangle.
    depth=0 is one classical iteration (hexagram), not the initial triangle.
    No six maps, triangle union, or fold used here.
    """
    if type(depth) is not int or not 0<=depth<=7: raise BudgetError('contour depth limit (local reference)')
    v=np.array([[0,1],[-SQRT3/2,-.5],[SQRT3/2,-.5]])
    R=np.array([[.5,SQRT3/2],[-SQRT3/2,.5]]) # clockwise outward 60 degrees, CCW contour
    for _ in range(depth+1):
        e=(np.roll(v,-1,axis=0)-v)/3
        v=np.stack((v,v+e,v+e+e@R.T,v+2*e),axis=1).reshape(-1,2)
    return v


def contour_sdf(points,vertices):
    """Independent segment distances + even-odd polygon membership, FP64."""
    p=baseline.points64(points); d=np.full(len(p),np.inf); inside=np.zeros(len(p),bool)
    x,y=p.T
    for a,b in zip(vertices,np.roll(vertices,-1,axis=0)):
        e=b-a; w=p-a
        t=np.clip((w@e)/(e@e),0,1)
        z=w-t[:,None]*e
        np.minimum(d,np.hypot(z[:,0],z[:,1]),out=d)
        if b[1]!=a[1]:
            inside^=((a[1]>y)!=(b[1]>y)) & (x<a[0]+(y-a[1])*e[0]/e[1])
    return np.where(inside,-d,d)


def periodic_gaps(points):
    """Published bar pattern only; Euclidean remainder convention chosen.
    Negate the union of three bars to make the gaps negative. No clipping;
    this is NOT the full repetition algorithm in the linked Halfspace demo.
    """
    p=baseline.points64(points)
    axes=np.array([[0,1],[-SQRT3/2,-.5],[SQRT3/2,-.5]])
    fields=np.abs(np.remainder(p@axes.T+.5,1.)-.5)-1/6
    return -fields.min(axis=1)
