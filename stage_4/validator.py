"""Independent Stage 1 certificate checker. No imports from Stage 4 search.
Root recursive_min only; no rewrite authorization for other rule families.
"""
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from math import comb
import sympy as sp
from stage_2.exact import NumberReader, InputError, BudgetError, canonical, sign, eq, normalize
from stage_2.model import Circle, Polygon, Similarity, vec, clean, polygon, map_leaf, load_json

I=sp.ImmutableMatrix(sp.eye(3)); Z=vec([0,0])
FIELDS=set('schema_version rule_id input_hash policy_hash node_path depth scale source_maps reference_id group generators center K base_invariance_witnesses correspondence H chamber_representatives sign_vectors action target_chamber reflection_sequence chamber_path spatial_proof invariant_mode valid_depth field_rule replacement_ast'.split())
@dataclass(frozen=True)
class Policy:
    group_cap: int=16
    work_cap: int=1000000
    path_cap: int=256
    vertex_cap: int=256
    byte_cap: int=1000000
    def digest(self): return digest(self.__dict__)
@dataclass(frozen=True)
class Result:
    valid: bool
    reason: str
    work: int
    certificate_hash: str|None=None

def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def require(v, msg):
    if not v: raise InputError(msg)
def key(m): return tuple(canonical(x) for x in m)
def same(a,b): return key(a)==key(b)
def pt(g,p): return clean(g[:2,:2]*p+g[:2,2])
def matrix(t): return clean((t.scale*t.orthogonal).row_join(t.translation).col_join(sp.Matrix([[0,0,1]])))
def strict_json(text,cap):
    require(type(text) is str and len(text.encode())<=cap,'certificate byte limit')
    def pairs(xs):
        d={}
        for k,v in xs:
            require(k not in d,'duplicate key'); d[k]=v
        return d
    def bad(x): raise InputError('nonexact JSON number')
    return json.loads(text,object_pairs_hook=pairs,parse_float=bad,parse_constant=bad)
def fields(x,k): require(type(x) is dict and set(x)==set(k),'fields')
def seq(x,n=None,cap=100000):
    require(type(x) is list and len(x)<=cap and (n is None or len(x)==n),'array'); return x
def index(i,n): require(type(i) is int and 0<=i<n,'index'); return i
def ints(x): require(type(x) is list and all(type(i) is int for i in x),'integer list'); return x

# Cache only pure, exact predicates derived from checked operands, not
# certificate verdicts. The caller still parses and checks every field and
# charges the same logical work on every invocation, including cache hits.
@lru_cache(maxsize=256)
def _polygon(vertices):
    return polygon(vertices)

@lru_cache(maxsize=512)
def _constraints(p):
    return tuple((vec([a[1]-b[1],b[0]-a[0]]),a)
                 for a,b in zip(p.vertices,p.vertices[1:]+p.vertices[:1]))

@lru_cache(maxsize=1024)
def _contains(outer,inner):
    if isinstance(outer,Circle):
        r=outer.radius-(inner.radius if isinstance(inner,Circle) else 0)
        if sign(r)<0: return False
        return all(sign(r*r-(p-outer.center).dot(p-outer.center))>=0 for p in ((inner.center,) if isinstance(inner,Circle) else inner.vertices))
    for n,a in _constraints(outer):
        if isinstance(inner,Circle):
            d=n.dot(inner.center-a)
            if sign(d)<0 or sign(d*d-inner.radius**2*n.dot(n))<0: return False
        elif any(sign(n.dot(v-a))<0 for v in inner.vertices): return False
    return True

@lru_cache(maxsize=1024)
def _chamber_contains(p,ns,c):
    return all(sign(n.dot(p-c))>=0 for n in ns)

@lru_cache(maxsize=1024)
def _hits(shape,ns,c):
    # Independent vertex enumeration of the intersection of a convex polygon
    # and closed camera halfplanes. Any vertex is either an original polygon
    # vertex, the common apex, or a wall/ORIGINAL edge intersection. Nonadjacent
    # polygon boundary lines cannot meet at another feasible vertex. All
    # camera lines meet at the apex. Parallel/coincident edges need only their
    # endpoints or the apex. No iterative clipping or search-module imports.
    if isinstance(shape,Circle):
        x=shape.center
        if _chamber_contains(x,ns,c): return True
        points=[c]
        for n in ns:
            y=clean(x-n*n.dot(x-c)/n.dot(n))
            if _chamber_contains(y,ns,c): points.append(y)
        return any(sign((x-y).dot(x-y)-shape.radius**2)<0 for y in points)
    vertices=[v for v in shape.vertices if _chamber_contains(v,ns,c)]
    if all(sign(n.dot(c-a))>=0 for n,a in _constraints(shape)):
        vertices.append(c)
    for n in ns:
        for a,b in zip(shape.vertices,shape.vertices[1:]+shape.vertices[:1]):
            da=normalize(n.dot(a-c)); db=normalize(n.dot(b-c))
            if sign(da)*sign(db)<0:
                p=clean(a+(b-a)*da/(da-db))
                if _chamber_contains(p,ns,c): vertices.append(p)
    # If each strict inequality holds at some vertex, the average of those
    # vertices satisfies all strict inequalities simultaneously by convexity.
    return bool(vertices) and all(any(sign(n.dot(v-c))>0 for v in vertices) for n in ns)

class Checker:
    def __init__(self,policy,runtime_work_cap=None):
        self.policy=policy; self.work=0; self.reader=NumberReader()
        self.runtime_work_cap=policy.work_cap if runtime_work_cap is None else min(policy.work_cap,runtime_work_cap)
    def charge(self,n):
        if n and self.work+n>self.runtime_work_cap:
            self.work=max(self.work+1,self.runtime_work_cap+1)
            raise BudgetError('validation work cap')
        self.work+=n
    def tick(self): self.charge(1)
    def num(self,x): return self.reader.read(x)
    def vector(self,x,n=2): return vec([self.num(v) for v in seq(x,n)])
    def mat(self,x): return clean(sp.Matrix([list(self.vector(r,3)) for r in seq(x,3)]))
    def shape(self,x):
        require(type(x) is dict,'envelope shape')
        if x.get('type')=='circle':
            fields(x,['type','center','radius']); r=self.num(x['radius']); require(sign(r)>0,'radius'); return Circle(self.vector(x['center']),r)
        fields(x,['type','vertices']); require(x['type']=='polygon','shape type')
        return _polygon(tuple(self.vector(v) for v in seq(x['vertices'],cap=self.policy.vertex_cap)))
    def contains(self,outer,inner):
        self.tick()
        return _contains(outer,inner)
    def hits(self,shape,ns,c):
        ns=tuple(ns)
        if isinstance(shape,Circle):
            if _chamber_contains(shape.center,ns,c): return True
            self.charge(len(ns))
        else:
            # Keep the original pair-enumeration logical work charge even
            # though the equivalent specialized enumeration is cheaper.
            self.charge(comb(len(ns)+len(shape.vertices),2))
        return _hits(shape,ns,c)
    def run(self,ast,w):
        fields(w,FIELDS)
        require(type(w['schema_version']) is int and w['schema_version']==1 and w['rule_id']=='reflection_orbit_recursive_min_v1','schema/rule')
        require(w['input_hash']==ast.digest() and w['policy_hash']==self.policy.digest() and w['node_path']==[],'binding')
        require(type(w['depth']) is int and w['depth']==ast.depth and ast.depth>0 and len(ast.maps)>1,'depth')
        s=self.num(w['scale']); require(sign(s)>0 and all(eq(t.scale,s) for t in ast.maps),'scale')
        T=[matrix(t) for t in ast.maps]; ids=[t.id for t in ast.maps]
        for row,t,m in zip(seq(w['source_maps'],len(T)),ast.maps,T):
            fields(row,['id','matrix']); require(row['id']==t.id and same(self.mat(row['matrix']),m),'source map')
        require(w['reference_id'] in ids,'reference'); r=ids.index(w['reference_id'])
        G=[self.mat(g) for g in seq(w['group'],cap=self.policy.group_cap)]; k=len(G); keys=[key(g) for g in G]; lookup={x:i for i,x in enumerate(keys)}
        require(k>=2 and len(lookup)==k and key(I) in lookup,'group members'); e=lookup[key(I)]
        def gi(m):
            v=lookup.get(key(m)); require(v is not None,'not in group'); return v
        for g in G:
            require(same(g[2,:],I[2,:]) and same(g[:2,:2].T*g[:2,:2],sp.eye(2)),'isometry')
        product=[]
        for g in G:
            row=[]
            for h in G: self.tick(); row.append(gi(clean(g*h)))
            product.append(row)
        require(all(e in row for row in product),'inverse')
        R=[i for i,g in enumerate(G) if eq(g[:2,:2].det(),-1) and product[i][i]==e]
        gens=ints(w['generators']); require(bool(gens) and len(set(gens))==len(gens) and set(gens)<=set(R) and k==2*len(R),'reflection generators')
        reached={e}; todo=[e]
        while todo:
            a=todo.pop()
            for b in gens:
                self.tick(); j=product[a][b]
                if j not in reached: reached.add(j); todo.append(j)
        require(len(reached)==k,'generation')
        c=self.vector(w['center']); require(all(same(pt(g,c),c) for g in G),'common center')
        # Structural witness: exact primitive permutation for every K member.
        base=[p.key() for p in ast.base]; K=[]; witnesses=[]
        for i,g in enumerate(G):
            self.tick(); t=Similarity(sp.Integer(1),g[:2,:2],g[:2,2],'g'); images=[map_leaf(t,p).key() for p in ast.base]
            if set(images)==set(base): K.append(i); witnesses.append([i,[base.index(v) for v in images]])
        require(ints(w['K'])==K,'K')
        require(digest(w['base_invariance_witnesses'])==digest(witnesses),'base witnesses')
        covG=set(); covT=set(); rows=seq(w['correspondence'],cap=k+len(T))
        require(len({tuple(ints(row)) for row in rows})==len(rows),'duplicate correspondence')
        for row in rows:
            a,b,h=ints(seq(row,3)); index(a,k); index(b,len(T)); index(h,k); self.tick()
            require(h in K and same(G[a]*T[r],T[b]*G[h]),'correspondence'); covG.add(a); covT.add(b)
        require(covG==set(range(k)) and covT==set(range(len(T))),'two way coverage')
        Kkeys={keys[i] for i in K}; H=[i for i,g in enumerate(G) if key(T[r].inv()*g*T[r]) in Kkeys]
        require(ints(w['H'])==H,'H')
        normals=[]
        for i in R:
            M=sp.eye(2)-G[i][:2,:2]; normals.append(clean(next(M[:,j] for j in range(2) if any(sign(v)!=0 for v in M[:,j]))))
        def sig(p): return tuple(sign(n.dot(p-c)) for n in normals)
        reps=[self.vector(v) for v in seq(w['chamber_representatives'],k)]; signs=[sig(p) for p in reps]
        require(len(set(signs))==k and all(0 not in v for v in signs),'chamber representatives')
        require(digest(w['sign_vectors'])==digest([list(v) for v in signs]),'sign vectors')
        action=[]
        for g in G:
            row=[]
            for p in reps:
                self.tick(); v=sig(pt(g,p)); require(v in signs,'action'); row.append(signs.index(v))
            require(len(set(row))==k,'permutation'); action.append(row)
        require(all(len({row[j] for row in action})==k for j in range(k)),'free action')
        require(digest(w['action'])==digest(action),'action witness')
        target=index(w['target_chamber'],k); allowed={action[h][target] for h in H}
        proof=w['spatial_proof']; fields(proof,['levels']); levels=[self.shape(x) for x in seq(proof['levels'],cap=65)]
        invariant=w['invariant_mode']=='all_finite_depths'
        require((invariant and w['valid_depth'] is None and len(levels)==1) or (w['invariant_mode']=='finite_prefix' and type(w['valid_depth']) is int and w['valid_depth']==ast.depth and len(levels)==ast.depth+1),'invariant scope')
        require(all(self.contains(levels[0],p) for p in ast.base),'base containment')
        for a,b in ([(levels[0],levels[0])] if invariant else zip(levels,levels[1:])):
            require(all(self.contains(b,map_leaf(t,a)) for t in ast.maps),'recursive containment')
        for b in (levels if invariant else levels[:-1]):
            shape=map_leaf(ast.maps[r],b)
            for j,v in enumerate(signs):
                self.tick()
                if j not in allowed: require(not self.hits(shape,[n*sg for n,sg in zip(normals,v)],c),'forbidden chamber')
        path=ints(seq(w['reflection_sequence'],cap=self.policy.path_cap)); require(set(path)<=set(R),'reflection path')
        # Direct replay of exact representative points, independent of BFS.
        points=reps[:]; masks=[(1<<k)-1]
        for a in path:
            j=R.index(a); n=normals[j]; sg=signs[target][j]
            for i,p in enumerate(points):
                self.tick()
                if sign(n.dot(p-c))*sg<0: points[i]=pt(G[a],p)
            mask=0
            for p in points: mask |= 1<<signs.index(sig(p))
            masks.append(mask)
        require(masks[-1]==1<<target and ints(w['chamber_path'])==masks,'chamber path')
        require(w['field_rule']=='stage1_exterior_distance_min','field rule')
        repl=w['replacement_ast']; fields(repl,['type','reference_id','depth','scale','scale_mode','reflection_sequence','target_chamber','base_hash'])
        require(repl['type']=='FoldedRecursiveMin' and repl['reference_id']==ids[r] and type(repl['depth']) is int and repl['depth']==ast.depth and eq(self.num(repl['scale']),s) and repl['scale_mode'] in ('per_level','factored_constant_power') and ints(repl['reflection_sequence'])==path and type(repl['target_chamber']) is int and repl['target_chamber']==target and repl['base_hash']==digest(ast.canonical_data()['base']),'replacement')

def validate(source_json,certificate_json,policy=Policy(),*,runtime_work_cap=None):
    checker=Checker(policy,runtime_work_cap)
    try:
        w=strict_json(certificate_json,policy.byte_cap)
        if isinstance(w,dict) and w.get('rule_id')=='source_max_prefix_v1':
            from .source_validator import validate_source
            return validate_source(source_json,certificate_json,policy,runtime_work_cap)
        ast=load_json(source_json); checker.run(ast,w)
        return Result(True,'OK',checker.work,digest(w))
    except BudgetError:
        return Result(False,'SEARCH_BUDGET_EXCEEDED',checker.work)
    except Exception as exc:
        # Fail closed, including malformed algebraic data and backend errors.
        return Result(False,'CERTIFICATE_INVALID: '+str(exc),checker.work)
