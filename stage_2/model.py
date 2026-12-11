"""JSON v1 -> immutable normalized source AST. No optimizer imports."""
from dataclasses import dataclass
from pathlib import Path
import hashlib, json
import sympy as sp
from .exact import InputError, BudgetError, NumberReader, normalize, sign, eq, canonical

MAX_FILE=1_000_000
MAX_MAPS=32
MAX_PRIMITIVES=128
MAX_VERTICES=256
MAX_DEPTH=64  # Stage 2 execution safety, not mathematical restriction

def keys(obj, names):
    if type(obj) is not dict or set(obj)!=set(names): raise InputError(f'expected fields {sorted(names)}')

def array(obj,n=None):
    if type(obj) is not list or (n is not None and len(obj)!=n): raise InputError('invalid array length/type')
    return obj

def vec(x): return sp.ImmutableMatrix(x)
def norm2(v): return normalize(v.dot(v))
def cross(a,b): return normalize(a[0]*b[1]-a[1]*b[0])
def clean(M): return sp.ImmutableMatrix(M).applyfunc(normalize)
def vkey(v): return tuple(canonical(x) for x in v)

@dataclass(frozen=True)
class Circle:
    center: sp.ImmutableMatrix
    radius: sp.Expr
    def key(self): return ('circle',vkey(self.center),canonical(self.radius))

@dataclass(frozen=True)
class Polygon:
    vertices: tuple
    def key(self):
        # Vertices normalized to CCW. Canonical cycle independent of starting vertex.
        keys=tuple(vkey(v) for v in self.vertices)
        return ('polygon',min(keys[i:]+keys[:i] for i in range(len(keys))))

@dataclass(frozen=True)
class Similarity:
    scale: sp.Expr
    orthogonal: sp.ImmutableMatrix
    translation: sp.ImmutableMatrix
    id: str
    def apply(self,p): return clean(self.scale*self.orthogonal*p+self.translation)
    def inverse(self):
        O=self.orthogonal.T; s=normalize(1/self.scale)
        return Similarity(s,O,clean(-s*O*self.translation),self.id)
    def key(self): return (canonical(self.scale),vkey(self.orthogonal),vkey(self.translation))

@dataclass(frozen=True)
class RecursiveMin:
    base: tuple
    maps: tuple
    depth: int
    raw_map_count: int
    raw_base_count: int
    def canonical_data(self):
        return {'schema_version':1,'operation':'recursive_min','depth':self.depth,
                'base':sorted(x.key() for x in self.base),'maps':sorted(t.key() for t in self.maps)}
    def digest(self):
        return hashlib.sha256(json.dumps(self.canonical_data(),separators=(',',':'),sort_keys=True).encode()).hexdigest()

def polygon(vertices,regular=False):
    n=len(vertices)
    if n<3 or len(set(vkey(v) for v in vertices))!=n: raise InputError('duplicate or too few polygon vertices')
    area=normalize(sum(cross(a,b) for a,b in zip(vertices,vertices[1:]+vertices[:1])))
    if sign(area)==0: raise InputError('degenerate polygon')
    if sign(area)<0: vertices=tuple(reversed(vertices))
    edges=[b-a for a,b in zip(vertices,vertices[1:]+vertices[:1])]
    for i,(a,e) in enumerate(zip(vertices,edges)):
        for j,v in enumerate(vertices):
            if j not in (i,(i+1)%n) and sign(cross(e,v-a))<=0:
                raise InputError('polygon must be strictly convex and ordered')
    if regular:
        lengths=[norm2(e) for e in edges]; turns=[normalize(e.dot(f)) for e,f in zip(edges,edges[1:]+edges[:1])]
        if not all(eq(x,lengths[0]) for x in lengths) or not all(eq(x,turns[0]) for x in turns):
            raise InputError('not a regular polygon')
    return Polygon(vertices)

def map_leaf(t,p):
    if isinstance(p,Circle): return Circle(t.apply(p.center),normalize(t.scale*p.radius))
    v=tuple(t.apply(x) for x in p.vertices)
    if sign(t.orthogonal.det())<0: v=tuple(reversed(v))
    return Polygon(v)

class Parser:
    def __init__(self): self.number=NumberReader(); self.leaves=0; self.vertices=0
    def vector(self,x): return vec([self.number.read(a) for a in array(x,2)])
    def mapping(self,o):
        keys(o,('id','direction','scale','orthogonal','translation'))
        if type(o['id']) is not str or not 0<len(o['id'])<=128: raise InputError('invalid map id')
        if o['direction'] not in ('forward','inverse'): raise InputError('invalid map direction')
        s=self.number.read(o['scale']); O=sp.ImmutableMatrix([list(self.vector(row)) for row in array(o['orthogonal'],2)])
        b=self.vector(o['translation'])
        if sign(s)<=0: raise InputError('scale must be positive')
        if any(sign(x)!=0 for x in O.T*O-sp.eye(2)) or not (eq(O.det(),1) or eq(O.det(),-1)):
            raise InputError('NON_UNIFORM_SCALE or nonorthogonal matrix')
        t=Similarity(s,O,b,o['id'])
        return t if o['direction']=='forward' else t.inverse()
    def base(self,o,level=0):
        if level>32: raise BudgetError('AST nesting limit')
        if type(o) is not dict: raise InputError('invalid base')
        typ=o.get('type')
        if typ=='union':
            keys(o,('type','children')); children=array(o['children'])
            if not children: raise InputError('empty union')
            return tuple(p for c in children for p in self.base(c,level+1))
        if typ=='similarity':
            keys(o,('type','child','map')); t=self.mapping(o['map'])
            return tuple(map_leaf(t,p) for p in self.base(o['child'],level+1))
        self.leaves+=1
        if self.leaves>MAX_PRIMITIVES: raise BudgetError('primitive limit')
        if typ=='circle':
            keys(o,('type','center','radius')); c=self.vector(o['center']); r=self.number.read(o['radius'])
            if sign(r)<=0: raise InputError('radius must be positive')
            return (Circle(c,r),)
        if typ in ('triangle','regular_polygon'):
            keys(o,('type','vertices')); raw=array(o['vertices'],3 if typ=='triangle' else None)
            self.vertices+=len(raw)
            if self.vertices>MAX_VERTICES: raise BudgetError('vertex limit')
            return (polygon(tuple(self.vector(v) for v in raw),typ=='regular_polygon'),)
        raise InputError('UNSUPPORTED_OPERATION: '+str(typ))
    def parse(self,o):
        keys(o,('schema_version','operation','depth','base','transforms'))
        if type(o['schema_version']) is not int or o['schema_version']!=1 or o['operation']!='recursive_min': raise InputError('schema/operation')
        d=o['depth']
        if type(d) is not int or d<0: raise InputError('depth must be nonnegative integer')
        if d>MAX_DEPTH: raise BudgetError('DEPTH_EXCEEDS_BUDGET')
        raw=array(o['transforms'])
        if not raw or len(raw)>MAX_MAPS: raise InputError('map count outside input profile')
        maps=[self.mapping(x) for x in raw]
        if len({t.id for t in maps})!=len(maps): raise InputError('duplicate map id')
        base=self.base(o['base'])
        def unique(vals):
            out={}
            for v in vals: out.setdefault(v.key(),v)
            return tuple(out.values())
        return RecursiveMin(unique(base),unique(maps),d,len(maps),len(base))

def load_json(text):
    if len(text.encode('utf-8'))>MAX_FILE: raise BudgetError('JSON byte limit')
    def pairs(xs):
        out={}
        for k,v in xs:
            if k in out: raise InputError('duplicate JSON key '+k)
            out[k]=v
        return out
    def bad(_): raise InputError('JSON floating literals/NaN/Inf forbidden; use exact strings')
    try: o=json.loads(text,object_pairs_hook=pairs,parse_float=bad,parse_constant=bad)
    except (json.JSONDecodeError,RecursionError) as e: raise InputError('invalid JSON') from e
    return Parser().parse(o)

def load_file(path):
    p=Path(path)
    if p.stat().st_size>MAX_FILE: raise BudgetError('JSON byte limit')
    return load_json(p.read_text(encoding='utf-8'))
