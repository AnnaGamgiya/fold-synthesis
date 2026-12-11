"""Local Stage 3 AST for the source max-field; no Stage 2 schema changes.
Only the recovered source fixture is interpreted here, not a public parser.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import sympy as sp
from stage_2.exact import NumberReader, InputError, BudgetError, eq, sign
from stage_2.baseline import points64, fp, MAX_COPIES, MAX_PRIMITIVE_POINT_EVALS
from stage_2.model import Parser

@dataclass(frozen=True)
class HalfPlane:
    normal: tuple
    offset: sp.Expr
@dataclass(frozen=True)
class Disk:
    center: tuple
    radius: sp.Expr
@dataclass(frozen=True)
class Combine:
    op: str
    children: tuple
@dataclass(frozen=True)
class Pullback:
    orthogonal: tuple
    child: object
@dataclass(frozen=True)
class PrefixMin:
    seed: object
    layer_zero: object
    maps: tuple
    depth: int
    output_scale: sp.Expr

FIXTURE=Path(__file__).with_name('keeter_source_ast.json')
def load(path=FIXTURE):
    obj=json.loads(Path(path).read_text()); reader=NumberReader(); parser=Parser()
    def vector(v): return tuple(reader.read(x) for x in v)
    def expression(e):
        op=e['op']
        if op=='halfplane':
            n=vector(e['normal']); d=reader.read(e['offset'])
            if len(n)!=2 or not eq(sum(x*x for x in n),1): raise InputError('unit normal required')
            return HalfPlane(n,d)
        if op=='circle':
            c=vector(e['center']); r=reader.read(e['radius'])
            if len(c)!=2 or sign(r)<=0: raise InputError('circle parameters')
            return Disk(c,r)
        if op in ('min','max'):
            if not e['children']: raise InputError('empty combine')
            return Combine(op,tuple(expression(x) for x in e['children']))
        if op=='orthogonal_pullback':
            a=tuple(vector(row) for row in e['matrix']); A=sp.Matrix(a)
            if A.shape!=(2,2) or any(not eq(x,0) for x in A.T*A-sp.eye(2)): raise InputError('orthogonal map required')
            return Pullback(a,expression(e['child']))
        raise InputError('unknown local AST operation')
    if obj['schema']!='stage3_source_v1' or obj['op']!='prefix_recursive_min': raise InputError('local AST only')
    depth=obj['depth']
    if type(depth) is not int or not 0<=depth<=64: raise InputError('depth')
    scale=reader.read(obj['output_scale'])
    if sign(scale)<=0: raise InputError('output scale')
    maps=tuple(parser.mapping(m) for m in obj['maps'])
    if not maps: raise InputError('empty maps')
    return PrefixMin(expression(obj['seed']),expression(obj['layer_zero']),maps,depth,scale)

def leaf_count(e):
    if isinstance(e,(HalfPlane,Disk)): return 1
    if isinstance(e,Pullback): return leaf_count(e.child)
    return sum(map(leaf_count,e.children))

def prepare(e):
    if isinstance(e,HalfPlane):
        n=fp(e.normal); d=float(e.offset); return lambda p:p@n-d
    if isinstance(e,Disk):
        c=fp(e.center); r=float(e.radius); return lambda p:np.hypot(*(p-c).T)-r
    if isinstance(e,Pullback):
        A=fp(e.orthogonal); f=prepare(e.child); return lambda p:f(p@A.T)
    fs=tuple(map(prepare,e.children)); op=np.minimum if e.op=='min' else np.maximum
    def run(p):
        out=fs[0](p)
        for f in fs[1:]: op(out,f(p),out=out)
        return out
    return run

def evaluate(ast,points,*,scaled=False):
    """Independent inverse-map expansion; no fold, source_field or snowflake import."""
    p=points64(points); n=ast.depth; k=len(ast.maps)
    copies=sum(k**j for j in range(1,n+1))
    if copies+2>MAX_COPIES or len(p)*(leaf_count(ast.seed)+copies*leaf_count(ast.layer_zero))>MAX_PRIMITIVE_POINT_EVALS:
        raise BudgetError('local source AST budget')
    seed=prepare(ast.seed); leaf=prepare(ast.layer_zero); maps=[]
    for t in ast.maps:
        inv=t.inverse(); maps.append((fp(inv.scale*inv.orthogonal),fp(inv.translation).reshape(2),float(t.scale)))
    def visit(q,j):
        if j==0: return leaf(q)
        out=np.full(len(q),np.inf)
        for A,b,s in maps: np.minimum(out,s*visit(q@A.T+b,j-1),out=out)
        return out
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        out=seed(p)
        for j in range(1,n+1): np.minimum(out,visit(p,j),out=out)
        if scaled: out*=float(ast.output_scale)
    if not np.all(np.isfinite(out)): raise InputError('nonfinite field')
    return out
