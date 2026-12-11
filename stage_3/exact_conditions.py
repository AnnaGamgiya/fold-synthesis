"""Exact checks of the already-known hand construction. Not a synthesizer."""
import sympy as sp
from stage_2.model import Similarity, map_leaf, clean
from stage_2.exact import eq
from .snowflake import model


def verify():
    m=model(); a=sp.sqrt(3); I=sp.eye(2)
    R=sp.Matrix([[-sp.Rational(1,2),-a/2],[-a/2,sp.Rational(1,2)]])
    S=sp.Matrix([[-sp.Rational(1,2),a/2],[a/2,sp.Rational(1,2)]])
    G=[clean(x) for x in (I,R,S,R*S,S*R,R*S*R)]
    assert len(set(G))==6 and all(clean(g*h) in G for g in G for h in G)
    zero=sp.ImmutableMatrix([0,0]); center=sp.ImmutableMatrix([0,sp.Rational(2,3)])
    assert all(clean(g.T*g)==I for g in G)
    base={p.key() for p in m.base}
    for i,g in enumerate(G):
        assert {map_leaf(Similarity(sp.Integer(1),g,zero,str(i)),p).key() for p in m.base}==base
    rows=[]
    for t in m.maps:
        hits=[(i,j) for i,g in enumerate(G) for j,h in enumerate(G)
              if clean(g*center)==t.translation and clean(g*h)==t.orthogonal]
        assert t.scale==sp.Rational(1,3) and len(hits)==1
        rows.append((t.id,*hits[0]))
    assert {i for _,i,_ in rows}==set(range(6))
    assert all(eq(v.dot(v),1) for p in m.base for v in p.vertices)
    assert all(eq(t.translation.dot(t.translation),sp.Rational(4,9)) for t in m.maps)
    # Top disk, radius 1/3, distance from center to either chamber wall 1/3.
    for n in (sp.Matrix([a/2,-sp.Rational(1,2)]),sp.Matrix([-a/2,-sp.Rational(1,2)])):
        assert eq(n.dot(n),1) and eq(n.dot(center),-sp.Rational(1,3))
    return {'group_order':len(G),'group_index':['I','R','S','RS','SR','RSR'],
            'source_maps_g_h':rows,'base_invariant':True,'unit_disk_invariant':True,
            'retained_disk_contained':True}

if __name__=='__main__':
    import json
    print(json.dumps(verify(),indent=2))
