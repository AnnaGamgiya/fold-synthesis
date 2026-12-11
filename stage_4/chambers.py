"""Exact chamber action and shortest uniform-cost conditional fold."""
from dataclasses import dataclass
from collections import deque
import sympy as sp
from stage_2.model import vec, clean
from stage_2.exact import sign, BudgetError
from .symmetry import I,Z,key,point,reflection,isometry,closure

@dataclass(frozen=True)
class Chambers:
    group: tuple
    center: object
    axes: tuple
    normals: tuple
    signatures: tuple
    action: tuple


def construct(G,work):
    G=tuple(sorted(G,key=key)); keys={key(g) for g in G}
    if len(keys)!=len(G) or key(I) not in keys or not all(isometry(g) for g in G): return None
    for a in G:
        for b in G:
            work.tick()
            if key(clean(a*b)) not in keys: return None
    axes=tuple(g for g in G if reflection(g))
    if not axes or len(G)!=2*len(axes): return None
    generated=closure(axes,work,len(G))
    if generated is None or {key(g) for g in generated}!=keys: return None
    c=clean(sum((point(g,Z) for g in G),Z)/len(G))
    if any(key(point(g,c))!=key(c) for g in G): return None
    normals=[]
    for r in axes:
        M=sp.eye(2)-r[:2,:2]
        normals.append(clean(next(M[:,i] for i in range(2) if any(sign(v)!=0 for v in M[:,i]))))
    def sig(v): return tuple(sign(n.dot(v-c)) for n in normals)
    v=next((c+vec([1,t]) for t in range(len(axes)+1) if 0 not in sig(c+vec([1,t]))),None)
    if v is None: return None
    reps={sig(point(g,v)):point(g,v) for g in G}
    if len(reps)!=len(G) or any(0 in k for k in reps): return None
    signatures=tuple(sorted(reps)); index={s:i for i,s in enumerate(signatures)}
    action=[]
    for g in G:
        row=[]
        for s in signatures:
            work.tick(); target=sig(point(g,reps[s]))
            if target not in index: return None
            row.append(index[target])
        if len(set(row))!=len(G): return None
        action.append(tuple(row))
    if any(len({row[i] for row in action})!=len(G) for i in range(len(G))): return None
    return Chambers(G,c,axes,tuple(normals),signatures,tuple(action))


def transitions(ch,target):
    idx={key(g):i for i,g in enumerate(ch.group)}
    return tuple(tuple(i if s[j]==ch.signatures[target][j] else ch.action[idx[key(r)]][i]
                       for i,s in enumerate(ch.signatures)) for j,r in enumerate(ch.axes))


def shortest(ch,target,work):
    if not 0<=target<len(ch.signatures): raise ValueError('invalid target')
    rows=transitions(ch,target); start=(1<<len(ch.signatures))-1; goal=1<<target
    work.bfs_state(); todo=deque([start]); paths={start:()}
    while todo:
        state=todo.popleft()
        if state==goal: return paths[state]
        for j,row in enumerate(rows):
            work.tick(); nxt=0
            for i,k in enumerate(row):
                if state & (1<<i): nxt |= 1<<k
            if nxt not in paths: work.bfs_state(); paths[nxt]=paths[state]+(j,); todo.append(nxt)
    return None


def fold(ch,target,path,p):
    for j in path:
        if sign(ch.normals[j].dot(p-ch.center))*ch.signatures[target][j]<0:
            p=point(ch.axes[j],p)
    return p
