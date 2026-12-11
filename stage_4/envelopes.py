"""Exact conservative envelopes; proposals are checked, not trusted certificates."""
from dataclasses import dataclass
from functools import cmp_to_key, lru_cache
import sympy as sp
from stage_2.model import Circle, Polygon, vec, clean, cross, map_leaf, polygon
from stage_2.exact import sign, normalize, BudgetError, InputError
from .symmetry import unique, Z


def extrema(values, direction=1):
    return max(values, key=cmp_to_key(lambda a,b: direction*sign(a-b)))

def length(v): return normalize(sp.sqrt(v.dot(v)))

def hull(points, work, cap=256):
    def cmp(a,b): return sign(a[0]-b[0]) or sign(a[1]-b[1])
    points=sorted(unique(points,cap),key=cmp_to_key(cmp))
    def half(seq):
        out=[]
        for p in seq:
            work.tick()
            while len(out)>1 and sign(cross(out[-1]-out[-2],p-out[-1]))<=0:
                work.tick(); out.pop()
            out.append(p)
        return out
    return polygon(tuple(half(points)[:-1]+half(reversed(points))[:-1]))

@lru_cache(maxsize=1024)
def contains(outer, inner):
    if isinstance(outer,Circle):
        if isinstance(inner,Circle): return sign(outer.radius-inner.radius-length(inner.center-outer.center))>=0
        return all(sign(outer.radius-length(p-outer.center))>=0 for p in inner.vertices)
    for a,b in zip(outer.vertices,outer.vertices[1:]+outer.vertices[:1]):
        e=b-a
        if isinstance(inner,Circle):
            if sign(cross(e,inner.center-a)-inner.radius*length(e))<0: return False
        elif any(sign(cross(e,p-a))<0 for p in inner.vertices): return False
    return True

@dataclass(frozen=True)
class Envelope:
    levels: tuple
    invariant: bool


@lru_cache(maxsize=256)
def _polygon(vertices): return polygon(vertices)

def verify(ast, envelope, work):
    levels=envelope.levels
    if not levels or len(levels)!=(1 if envelope.invariant else ast.depth+1): return False
    for b in levels:
        if isinstance(b,Circle):
            if sign(b.radius)<=0: return False
        elif isinstance(b,Polygon):
            try:
                if _polygon(b.vertices).vertices!=b.vertices: return False
            except InputError: return False
        else: return False
    for p in ast.base:
        work.tick()
        if not contains(levels[0],p): return False
    for a,b in ([(levels[0],levels[0])] if envelope.invariant else zip(levels,levels[1:])):
        for t in ast.maps:
            work.tick()
            if not contains(b,map_leaf(t,a)): return False
    return True


def propose(ast,work,hint_centers=(),cap=256):
    pts=tuple(v for p in ast.base for v in ((p.center,) if isinstance(p,Circle) else p.vertices))
    avg=lambda xs: clean(sum(xs,Z)/len(xs))
    centers=unique([Z,avg(pts),avg(tuple(t.translation for t in ast.maps)),*hint_centers],cap)
    out=[]
    def add(e):
        if not verify(ast,e,work): raise AssertionError('invalid proposed envelope')
        if e not in out: out.append(e)
    for c in centers:
        r=extrema([length(p.center-c)+p.radius if isinstance(p,Circle) else extrema([length(v-c) for v in p.vertices]) for p in ast.base])
        ds=[length(t.apply(c)-c) for t in ast.maps]
        if all(sign(1-t.scale)>0 or (sign(1-t.scale)==0 and sign(d)==0) for t,d in zip(ast.maps,ds)):
            R=extrema([r,*[normalize(d/(1-t.scale)) for t,d in zip(ast.maps,ds) if sign(1-t.scale)>0]])
            add(Envelope((Circle(c,R),),True))
        levels=[Circle(c,r)]
        for _ in range(ast.depth):
            work.tick(); r=extrema([normalize(d+t.scale*r) for t,d in zip(ast.maps,ds)])
            levels.append(Circle(c,r))
        add(Envelope(tuple(levels),False))
    if any(isinstance(p,Circle) for p in ast.base):
        low=[[],[]]; high=[[],[]]
        for p in ast.base:
            for i in range(2):
                low[i].extend([p.center[i]-p.radius] if isinstance(p,Circle) else [v[i] for v in p.vertices])
                high[i].extend([p.center[i]+p.radius] if isinstance(p,Circle) else [v[i] for v in p.vertices])
        a,b=[extrema(x,-1) for x in low]; c,d=[extrema(x) for x in high]
        base=hull([vec([a,b]),vec([c,b]),vec([c,d]),vec([a,d])],work,cap)
    else: base=hull(pts,work,cap)
    inv=Envelope((base,),True)
    if verify(ast,inv,work): add(inv)
    else:
        levels=[base]
        for _ in range(ast.depth):
            work.tick(); levels.append(hull([t.apply(v) for t in ast.maps for v in levels[-1].vertices],work,cap))
        add(Envelope(tuple(levels),False))
    return tuple(out)
