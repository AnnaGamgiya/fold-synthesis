"""Stage 4 development: exact candidate catalogue, not a fold certificate."""
from dataclasses import dataclass
from itertools import combinations, permutations
import sympy as sp
from stage_2.exact import canonical, eq, sign, BudgetError
from stage_2.model import clean, vec, Circle, map_leaf, Similarity

I = clean(sp.eye(3))
Z = vec([0, 0])

@dataclass
class Work:
    limit: int = 1_000_000
    used: int = 0
    bfs_states: int = 0
    def bfs_state(self):
        if self.bfs_states >= 100_000:
            raise BudgetError("SEARCH_BUDGET_EXCEEDED: BFS state cap")
        self.bfs_states += 1
    def tick(self):
        if self.used >= self.limit:
            raise BudgetError('SEARCH_BUDGET_EXCEEDED')
        self.used += 1

def key(m):
    return tuple(canonical(x) for x in m)

def affine(A, b):
    return clean(A.row_join(b).col_join(sp.Matrix([[0,0,1]])))

def matrix(t):
    return affine(t.scale*t.orthogonal, t.translation)

def point(g, p):
    return clean(g[:2,:2]*p + g[:2,2])

def isometry(g):
    return (g.shape == (3,3) and key(g[2,:]) == key(I[2,:])
            and key(g[:2,:2].T*g[:2,:2]) == key(sp.eye(2)))

def reflection(g):
    return isometry(g) and eq(g[:2,:2].det(), -1) and key(g*g)==key(I)

def structural_invariance(g, base):
    if not isometry(g): return False
    t = Similarity(sp.Integer(1), clean(g[:2,:2]), clean(g[:2,2]), 'symmetry')
    return {map_leaf(t,p).key() for p in base} == {p.key() for p in base}

def unique(items, cap=4096):
    out = {}
    for item in items:
        out.setdefault(key(item),item)
        if len(out)>cap: raise BudgetError('SEARCH_BUDGET_EXCEEDED: catalogue cap')
    return tuple(out[k] for k in sorted(out))

def anchors(ast, extra=()):
    return unique([Z, *extra, *(v for p in ast.base for v in ((p.center,) if isinstance(p,Circle) else p.vertices))],256)

def catalogue(base, A, work, cap=4096):
    # Both orientations for each ordered pair of equal-length segments.
    def basis(u): return u.row_join(vec([-u[1],u[0]]))
    segments = [(a,b,clean(b-a)) for a,b in permutations(A,2)]
    out = {key(I):I}
    for a,b,u in segments:
        for c,d,v in segments:
            work.tick()
            if not eq(u.dot(u),v.dot(v)): continue
            for sg in (-1,1):
                work.tick()
                O=clean(basis(v)*sp.diag(1,sg)*basis(u).inv())
                g=affine(O,clean(c-O*a))
                k=key(g)
                if k not in out and structural_invariance(g,base):
                    out[k]=g
                    if len(out)>cap: raise BudgetError('SEARCH_BUDGET_EXCEEDED: J cap')
    return tuple(out[k] for k in sorted(out))

def candidates(ast,A,J,work,cap=4096):
    T=[matrix(t) for t in ast.maps]
    inv=[clean(t.inv()) for t in T]
    out={}
    def add(g):
        if reflection(g):
            out.setdefault(key(g),g)
            if len(out)>cap: raise BudgetError('SEARCH_BUDGET_EXCEEDED: R cap')
    for i,t in enumerate(T):
        for u in T:
            for h in J:
                work.tick(); add(clean(u*h*inv[i]))
    for a in A:
        for x,y in combinations([point(t,a) for t in T],2):
            work.tick()
            n=clean(y-x)
            if sign(n.dot(n))==0: continue
            O=clean(sp.eye(2)-2*n*n.T/n.dot(n)); z=(x+y)/2
            add(affine(O,clean(z-O*z)))
    return tuple(out[k] for k in sorted(out))

def orbit_anchor_filter(ast, R, work):
    """Necessary (not sufficient) condition for two-way orbit coverage.

    Structural base symmetries permute its unique primitive anchor points,
    hence fix their centroid c. Any admissible G permutes {T_i(c)}.
    Charge each input anchor, map image, candidate and tested image to Work.
    No approximate comparisons; no changes to independent validation.
    """
    pts = {}
    for primitive in ast.base:
        for p in ((primitive.center,) if isinstance(primitive, Circle) else primitive.vertices):
            work.tick()
            pts.setdefault(key(p), p)
    c = clean(sum((pts[k] for k in sorted(pts)), Z) / len(pts))
    images = {}
    for t in ast.maps:
        work.tick()
        p = t.apply(c)
        images.setdefault(key(p), p)
    keys = set(images)
    ordered = tuple(images[k] for k in sorted(images))
    out = []
    for g in R:
        work.tick()
        for p in ordered:
            work.tick()
            if key(point(g, p)) not in keys:
                break
        else:
            out.append(g)
    return tuple(out)


def closure(gens,work,cap=16):
    out={key(I):I}; todo=[I]
    while todo:
        a=todo.pop()
        for r in gens:
            work.tick(); b=clean(r*a); k=key(b)
            if k not in out:
                out[k]=b; todo.append(b)
                if len(out)>cap: return None
    return tuple(out[k] for k in sorted(out))

def groups(R,work,cap=16,group_cap=256):
    start=(I,); seen={tuple(map(key,start)):start}; todo=[start]; outside=0
    while todo:
        G=todo.pop(0); gkeys={key(g) for g in G}
        for r in R:
            work.tick()
            if key(r) in gkeys: continue
            H=closure((*G,r),work,cap)
            if H is None: outside+=1; continue
            k=tuple(map(key,H))
            if k not in seen:
                seen[k]=H; todo.append(H)
                if len(seen)-1>group_cap: raise BudgetError('SEARCH_BUDGET_EXCEEDED: groups cap')
    return tuple(seen[k] for k in sorted(seen) if len(seen[k])>1),outside

def orbit_matches(ast,G,reference,work):
    """Return exact two-way coverage witnesses, or None. Not a certificate."""
    K={key(g):g for g in G if structural_invariance(g,ast.base)}
    T=[matrix(t) for t in ast.maps]
    inv=[clean(t.inv()) for t in T]
    if not all(eq(t.scale,ast.maps[reference].scale) for t in ast.maps): return None
    rows=[]
    for gi,g in enumerate(G):
        for i,m in enumerate(inv):
            work.tick()
            h=clean(m*g*T[reference]); k=key(h)
            if k in K: rows.append((gi,i,K[k]))
    if {r[0] for r in rows}!=set(range(len(G))) or {r[1] for r in rows}!=set(range(len(T))): return None
    return tuple(rows)
