"""Exact spatial test for Stage 1 fields. Not applicable to Stage 3 max field."""
from stage_2.model import Circle, clean, map_leaf, vec
from stage_2.exact import sign, normalize
from .symmetry import key, matrix, structural_invariance
from .envelopes import extrema, verify


def stabilizer(ast,ch,reference,work):
    K={key(g) for g in ch.group if structural_invariance(g,ast.base)}
    T=matrix(ast.maps[reference]); inv=T.inv(); out=[]
    for i,g in enumerate(ch.group):
        work.tick()
        if key(clean(inv*g*T)) in K: out.append(i)
    return tuple(out)


def forbidden_intersection(shape,ch,cam,work):
    ns=tuple(n*s for n,s in zip(ch.normals,ch.signatures[cam]))
    c=ch.center
    if isinstance(shape,Circle):
        w=shape.center-c
        if all(sign(n.dot(w))>=0 for n in ns): return True
        # All boundary rays (or both directions of the sole line).
        ds=[normalize(w.dot(w))]
        for n in ns:
            for v in (vec([-n[1],n[0]]),vec([n[1],-n[0]])):
                work.tick()
                if all(sign(m.dot(v))>=0 for m in ns):
                    d=normalize(w.dot(v))
                    if sign(d)>0: ds.append(normalize(w.dot(w)-d*d/v.dot(v)))
        return sign(extrema(ds,-1)-shape.radius**2)<0
    # Clip by all closed halfplanes, retaining boundary vertices.
    vs=list(shape.vertices)
    for n in ns:
        out=[]
        for a,b in zip(vs,vs[1:]+vs[:1]):
            work.tick(); x=normalize(n.dot(a-c)); y=normalize(n.dot(b-c))
            if sign(x)>=0: out.append(a)
            if sign(x)*sign(y)<0: out.append(clean(a+(b-a)*x/(x-y)))
        vs=out
        if not vs: return False
    return all(any(sign(n.dot(v-c))>0 for v in vs) for n in ns)


def spatial_ok(ast,ch,reference,target,envelope,work):
    if not verify(ast,envelope,work): return False
    H=stabilizer(ast,ch,reference,work)
    allowed={ch.action[i][target] for i in H}
    levels=envelope.levels if envelope.invariant else envelope.levels[:-1]
    for b in levels:
        a=map_leaf(ast.maps[reference],b)
        for cam in range(len(ch.signatures)):
            work.tick()
            if cam not in allowed and forbidden_intersection(a,ch,cam,work): return False
    return True
