"""Serialize search witnesses. Untrusted by validator; no authority to rewrite."""
import json
import sympy as sp
from stage_2.exact import canonical, sign, X, MAX_BITS
from stage_2.model import Circle, vec, clean, Similarity, map_leaf
from .symmetry import key, matrix, point, structural_invariance, orbit_matches
from .chambers import transitions
from .spatial import stabilizer
from .validator import Policy, digest


def number(x):
    k=canonical(x)
    if k[0]=='q': return str(sp.Rational(k[1],k[2]))
    # Canonical quadratic roots can be encoded in the existing exact-number
    # grammar as r ± sqrt(d). This preserves the isolated root (positive
    # leading coefficient, sorted real roots) without expensive CRootOf
    # arithmetic in later checks. Keep the general root encoding as fallback
    # if the rational operands would exceed the accepted parser bounds.
    if len(k[1])==3:
        a,b,c=k[1]
        disc=b*b-4*a*c
        if disc>0 and k[2] in (0,1):
            r=sp.Rational(-b,2*a)
            d=sp.Rational(disc,4*a*a)
            if all(max(int(v.p).bit_length(),int(v.q).bit_length())<=MAX_BITS
                   and len(str(v))<=2500 for v in (r,d)):
                radical={'sqrt':str(d)}
                if k[2]==0: radical={'neg':radical}
                return {'add':[str(r),radical]} if r else radical
    p=sp.Poly.from_list(k[1],gens=X)
    intervals=p.intervals()
    lo,hi=intervals[k[2]][0]
    if lo==hi: raise ValueError('unexpected rational root')
    return {'root':{'poly':list(k[1]),'interval':[str(lo),str(hi)]}}

def vector(x): return [number(v) for v in x]
def mat(x): return [vector(row) for row in x.tolist()]
def shape(x):
    if isinstance(x,Circle): return {'type':'circle','center':vector(x.center),'radius':number(x.radius)}
    return {'type':'polygon','vertices':[vector(v) for v in x.vertices]}

def export(ast,ch,reference,target,path,envelope,work,policy=Policy()):
    G=ch.group; idx={key(g):i for i,g in enumerate(G)}; T=[matrix(t) for t in ast.maps]
    K=[i for i,g in enumerate(G) if structural_invariance(g,ast.base)]
    base=[p.key() for p in ast.base]; bw=[]
    for i in K:
        g=G[i]; t=Similarity(sp.Integer(1),g[:2,:2],g[:2,2],'g')
        bw.append([i,[base.index(map_leaf(t,p).key()) for p in ast.base]])
    matches=orbit_matches(ast,G,reference,work)
    if matches is None: raise ValueError('no coverage')
    rows=[(g,i,idx[key(h)]) for g,i,h in matches]
    cover=set(next(row for row in rows if row[0]==g) for g in range(len(G)))
    cover.update(next(row for row in rows if row[1]==i) for i in range(len(T)))
    def sig(p): return tuple(sign(n.dot(p-ch.center)) for n in ch.normals)
    v=next(ch.center+vec([1,t]) for t in range(len(ch.axes)+1) if 0 not in sig(ch.center+vec([1,t])))
    reps={sig(point(g,v)):point(g,v) for g in G}
    axis_indices=[idx[key(r)] for r in ch.axes]; path_indices=[axis_indices[j] for j in path]
    current=set(range(len(G))); masks=[(1<<len(G))-1]; trans=transitions(ch,target)
    for j in path:
        current={trans[j][i] for i in current}; masks.append(sum(1<<i for i in current))
    scale=number(ast.maps[reference].scale); ref=ast.maps[reference].id
    return {'schema_version':1,'rule_id':'reflection_orbit_recursive_min_v1','input_hash':ast.digest(),'policy_hash':policy.digest(),'node_path':[], 'depth':ast.depth,'scale':scale,
      'source_maps':[{'id':t.id,'matrix':mat(m)} for t,m in zip(ast.maps,T)],'reference_id':ref,'group':[mat(g) for g in G],'generators':axis_indices,'center':vector(ch.center),
      'K':K,'base_invariance_witnesses':bw,'correspondence':[list(row) for row in sorted(cover)],'H':list(stabilizer(ast,ch,reference,work)),
      'chamber_representatives':[vector(reps[s]) for s in ch.signatures],'sign_vectors':[list(s) for s in ch.signatures],'action':[list(r) for r in ch.action], 'target_chamber':target,'reflection_sequence':path_indices,'chamber_path':masks,
      'spatial_proof':{'levels':[shape(s) for s in envelope.levels]},'invariant_mode':'all_finite_depths' if envelope.invariant else 'finite_prefix','valid_depth':None if envelope.invariant else ast.depth,'field_rule':'stage1_exterior_distance_min',
      'replacement_ast':{'type':'FoldedRecursiveMin','reference_id':ref,'depth':ast.depth,'scale':scale,'scale_mode':'per_level','reflection_sequence':path_indices,'target_chamber':target,'base_hash':digest(ast.canonical_data()['base'])}}
