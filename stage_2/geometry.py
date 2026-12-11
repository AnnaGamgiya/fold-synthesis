"""Independent numerical geometry calibration, not a proof of True SDF.
Forward expansion; arrangement of line segments and exact-shape circle arcs
represented in FP64. No calls to baseline or synthesis. Small instances only.
"""
from dataclasses import dataclass
import math
import numpy as np
import sympy as sp
from functools import lru_cache
from .model import Circle, Polygon
from .exact import InputError, BudgetError, eq, sign

TAU=2*math.pi
MAX_SHAPES=256
MAX_BOUNDARY_PIECES=2048

class GeometryResolutionError(InputError):
    """Numerical calibration is inconclusive; never treat it as a certificate."""
    pass

def cross(a,b): return float(a[0]*b[1]-a[1]*b[0])
def norm(a): return float(np.linalg.norm(a))
def unit(a): return a/norm(a)

def expand(model,max_shapes=MAX_SHAPES):
    n=model.depth; k=len(model.maps)
    if len(model.base)*k**n>max_shapes: raise BudgetError('geometry shape limit')
    shapes=[]
    for p in model.base:
        if isinstance(p,Circle): shapes.append(('c',np.array(p.center,float).reshape(2),float(p.radius)))
        elif isinstance(p,Polygon): shapes.append(('p',np.array([list(v) for v in p.vertices],float)))
    maps=[(np.array(t.scale*t.orthogonal,float),np.array(t.translation,float).reshape(2),float(t.scale),float(t.orthogonal.det())<0) for t in model.maps]
    for _ in range(n):
        out=[]
        for A,b,s,flip in maps:
            for p in shapes:
                if p[0]=='c': out.append(('c',A@p[1]+b,s*p[2]))
                else:
                    v=p[1]@A.T+b
                    out.append(('p',v[::-1] if flip else v))
        shapes=out
    for p in shapes:
        if not np.all(np.isfinite(p[1])): raise InputError('nonfinite expanded geometry')
        if p[0]=='c' and (not math.isfinite(p[2]) or p[2]<=0): raise InputError('invalid expanded circle')
        if p[0]=='p' and np.any(np.linalg.norm(np.roll(p[1],-1,axis=0)-p[1],axis=1)==0): raise InputError('collapsed expanded polygon')
    return shapes

def exact_expansion(model,max_shapes=MAX_SHAPES):
    """Exact forward metadata for ambiguous coincident-boundary predicates.
    No baseline evaluation or folding. Expressions are expanded lazily in predicates.
    """
    if len(model.base)*len(model.maps)**model.depth>max_shapes:
        raise BudgetError('exact geometry shape limit')
    def v(x): return sp.ImmutableMatrix(x)
    def apply(t,q): return v((t.scale*t.orthogonal*q+t.translation).applyfunc(sp.expand))
    shapes=[('c',p.center,p.radius) if isinstance(p,Circle) else ('p',p.vertices) for p in model.base]
    for _ in range(model.depth):
        nxt=[]
        for t in model.maps:
            flip=sign(t.orthogonal.det())<0
            for p in shapes:
                if p[0]=='c': nxt.append(('c',apply(t,p[1]),sp.expand(t.scale*p[2])))
                else:
                    vs=tuple(apply(t,q) for q in p[1]); nxt.append(('p',vs[::-1] if flip else vs))
        shapes=nxt
    return shapes

def ex_cross(a,b): return sp.expand(a[0]*b[1]-a[1]*b[0])

@lru_cache(maxsize=16384)
def collinear(a,b,c,d):
    return eq(ex_cross(b-a,d-c),0) and eq(ex_cross(b-a,c-a),0)

@lru_cache(maxsize=16384)
def same_circle(c,r,d,s):
    return all(eq(a,b) for a,b in zip(c,d)) and eq(r,s)

@dataclass
class Segment:
    owner: int
    a: np.ndarray
    b: np.ndarray
    exact: tuple|None=None
    def point(self,t): return self.a+t*(self.b-self.a)
    def inward(self,t):
        d=unit(self.b-self.a); return np.array([-d[1],d[0]])
    def param(self,p):
        d=self.b-self.a; return float((p-self.a)@d/(d@d))
    def distance(self,p,lo,hi):
        a=self.point(lo); b=self.point(hi); d=b-a
        t=np.clip((p-a)@d/(d@d),0,1)
        return np.linalg.norm(p-a-t[:,None]*d,axis=1)

@dataclass
class Arc:
    owner: int
    c: np.ndarray
    r: float
    exact: tuple|None=None
    def point(self,t): return self.c+self.r*np.array([math.cos(t),math.sin(t)])
    def inward(self,t): return -np.array([math.cos(t),math.sin(t)])
    def param(self,p): return math.atan2(*(p-self.c)[::-1])%TAU
    def distance(self,p,lo,hi):
        w=p-self.c; r=np.linalg.norm(w,axis=1); ang=np.mod(np.arctan2(w[:,1],w[:,0]),TAU)
        ends=np.minimum(np.linalg.norm(p-self.point(lo),axis=1),np.linalg.norm(p-self.point(hi),axis=1))
        return np.where((ang>=lo)&(ang<=hi),np.abs(r-self.r),ends)

def curves(shapes,exacts):
    if len(shapes)!=len(exacts): raise InputError('FP64/exact expansion length mismatch')
    out=[]
    for i,p in enumerate(shapes):
        if p[0]!=exacts[i][0]: raise InputError('FP64/exact expansion kind mismatch')
        if p[0]=='c': out.append(Arc(i,p[1],p[2],exacts[i][1:]))
        else:
            ev=exacts[i][1]
            out.extend(Segment(i,a,b,(ev[j],ev[(j+1)%len(ev)])) for j,(a,b) in enumerate(zip(p[1],np.roll(p[1],-1,axis=0))))
    if len(out)>MAX_BOUNDARY_PIECES: raise BudgetError('geometry curve limit')
    return out

def intersections(a,b,eps):
    """All intersection endpoints; coincident arcs need no splits."""
    if isinstance(a,Segment) and isinstance(b,Segment):
        u=a.b-a.a; v=b.b-b.a; w=b.a-a.a; den=cross(u,v)
        if abs(den)<=eps*max(norm(u),norm(v)):
            if abs(cross(w,u))>eps*norm(u): return []
            return [p for p in (a.a,a.b,b.a,b.b) if -eps/norm(u)<=a.param(p)<=1+eps/norm(u) and -eps/norm(v)<=b.param(p)<=1+eps/norm(v)]
        t=cross(w,v)/den; s=cross(w,u)/den
        return [a.point(t)] if -eps/norm(u)<=t<=1+eps/norm(u) and -eps/norm(v)<=s<=1+eps/norm(v) else []
    if isinstance(a,Arc) and isinstance(b,Segment): return intersections(b,a,eps)
    if isinstance(a,Segment):
        u=a.b-a.a; length=norm(u); v=u/length; w=b.c-a.a; h=float(w@v)
        z=b.r*b.r-float((w-h*v)@(w-h*v))
        tol=eps*max(b.r,eps)*4
        if z < -tol: return []
        delta=math.sqrt(max(0,z)); return [a.a+t*v for t in (h-delta,h+delta) if -eps<=t<=length+eps]
    w=b.c-a.c; d=norm(w)
    if d<=eps: return [] # concentric or coincident
    if d>a.r+b.r+eps or d<abs(a.r-b.r)-eps: return []
    x=(d*d+a.r*a.r-b.r*b.r)/(2*d); z=a.r*a.r-x*x
    if z < -eps*max(a.r,b.r)*4: return []
    v=w/d; normal=np.array([-v[1],v[0]]); off=math.sqrt(max(z,0))
    return [a.c+x*v+off*normal,a.c+x*v-off*normal]

def constraints(shape,p):
    """Positive slack = strict interior, zero = boundary; normalized lengths."""
    if shape[0]=='c': return np.array([shape[2]-norm(p-shape[1])])
    v=shape[1]; e=np.roll(v,-1,axis=0)-v; w=p-v
    return (e[:,0]*w[:,1]-e[:,1]*w[:,0])/np.linalg.norm(e,axis=1)

def hidden(curve,t,shapes,exacts,eps):
    p=curve.point(t); inward=curve.inward(t); outward=-inward
    for j,s in enumerate(shapes):
        if j==curve.owner: continue
        slack=constraints(s,p)
        if np.all(slack>eps): return True
        if np.any(slack < -eps): continue
        # Midpoints of open pieces cannot be on another boundary except on
        # coincident curves, if all intersections were resolved. An unresolved
        # near-contact is not evidence that an internal seam may be erased.
        if isinstance(curve,Segment) and s[0]=='p':
            v=s[1]; e=np.roll(v,-1,axis=0)-v
            normals=np.column_stack([-e[:,1],e[:,0]])/np.linalg.norm(e,axis=1)[:,None]
            on=np.abs(slack)<=eps; ev=exacts[j][1]
            if np.any(on) and all(collinear(*curve.exact,ev[i],ev[(i+1)%len(ev)]) for i in np.flatnonzero(on)):
                # A coincident supporting line does not certify membership in
                # the finite edge near an unresolved endpoint. Reject ambiguity
                # rather than erasing a potentially exposed boundary piece.
                for i in np.flatnonzero(on):
                    length=norm(e[i]); along=float((p-v[i])@(e[i]/length))
                    if not eps < along < length-eps:
                        raise GeometryResolutionError('unresolved coincident-edge endpoint; numerical SDF unknown')
                if np.all(normals[on]@outward>0.5): return True
                continue  # same interior side, external boundary remains
        if isinstance(curve,Arc) and s[0]=='c' and same_circle(*curve.exact,*exacts[j][1:]):
            continue
        raise GeometryResolutionError('unresolved near-contact at boundary midpoint; numerical SDF unknown')
    return False

@dataclass
class Boundary:
    shapes: list
    pieces: list
    epsilon: float
    def sdf(self,points):
        p=np.asarray(points,dtype=float)
        if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all(): raise InputError('invalid geometry points')
        if not self.pieces: raise InputError('empty external boundary')
        dist=np.full(len(p),np.inf); inside=np.zeros(len(p),dtype=bool)
        for c,lo,hi in self.pieces: np.minimum(dist,c.distance(p,lo,hi),out=dist)
        for s in self.shapes:
            if s[0]=='c': inside|=np.linalg.norm(p-s[1],axis=1)<=s[2]
            else:
                v=s[1]; e=np.roll(v,-1,axis=0)-v; w=p[:,None,:]-v
                inside|=(e[:,0]*w[...,1]-e[:,1]*w[...,0]>=0).all(axis=1)
        # On an erased seam the point is still in the closed union.
        return np.where(inside,-dist,dist)

def boundary(model,*,max_shapes=MAX_SHAPES,relative_epsilon=1e-12):
    shapes=expand(model,max_shapes); exacts=exact_expansion(model,max_shapes); cs=curves(shapes,exacts)
    magnitude=max([1.0]+[float(np.max(np.abs(s[1])))+(s[2] if s[0]=='c' else 0) for s in shapes])
    eps=relative_epsilon*magnitude
    if not math.isfinite(eps) or eps<=0: raise InputError('invalid boundary epsilon')
    for c in cs:
        length=norm(c.b-c.a) if isinstance(c,Segment) else c.r
        if length<=100*eps: raise InputError('geometry resolution too small for FP64 calibration')
    cuts=[[0.,1. if isinstance(c,Segment) else TAU] for c in cs]
    for i,a in enumerate(cs):
        for j in range(i+1,len(cs)):
            b=cs[j]
            if a.owner==b.owner: continue
            for p in intersections(a,b,eps):
                for t,c in ((i,a),(j,b)):
                    high=1. if isinstance(c,Segment) else TAU
                    cuts[t].append(float(np.clip(c.param(p),0,high)))
    pieces=[]
    for c,cc in zip(cs,cuts):
        tol=eps/(norm(c.b-c.a) if isinstance(c,Segment) else c.r)
        unique=[]
        for t in sorted(cc):
            if not unique or t-unique[-1]>tol: unique.append(t)
            elif t==cc[1]: unique[-1]=t
        for lo,hi in zip(unique,unique[1:]):
            if hi-lo>tol and not hidden(c,(lo+hi)/2,shapes,exacts,eps): pieces.append((c,lo,hi))
    return Boundary(shapes,pieces,eps)

def expanded_min(model,points,*,max_shapes=MAX_SHAPES):
    """Independent direct-map min of the expanded primitives (not true union SDF)."""
    p=np.asarray(points,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all(): raise InputError('invalid geometry points')
    out=np.full(len(p),np.inf)
    for i,s in enumerate(expand(model,max_shapes)):
        if s[0]=='c': d=np.hypot(p[:,0]-s[1][0],p[:,1]-s[1][1])-s[2]
        else:
            v=s[1]; d=np.full(len(p),np.inf); inside=np.ones(len(p),bool)
            for a,b in zip(v,np.roll(v,-1,axis=0)):
                seg=Segment(i,a,b); np.minimum(d,seg.distance(p,0,1),out=d)
                e=b-a; w=p-a; inside &= e[0]*w[:,1]-e[1]*w[:,0]>=0
            d=np.where(inside,-d,d)
        np.minimum(out,d,out=out)
    return out
