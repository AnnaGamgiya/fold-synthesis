"""Finite baseline functions and loop-based folded shader from a revalidated Stage 4 pair."""
import json, math
import numpy as np
import sympy as sp
from stage_2.model import load_json, Circle, Polygon
from stage_2.exact import NumberReader, InputError, BudgetError
from stage_3.source_ast import HalfPlane, Disk, Combine, Pullback
from stage_4.validator import validate, Policy, digest
from stage_4.orchestrator import _ir
from stage_4.source_validator import parse
from stage_4.source_ir import source_ir

# Development code-generation cap, not a change to the Stage 4 search policy.
MAX_BASELINE_LEAVES = 4096

def number(v):
    with np.errstate(over='ignore', under='ignore'):
        f = np.float32(float(v))
    if not math.isfinite(float(f)) or (v != 0 and f == 0):
        raise InputError('constant not representable in FP32')
    s = format(float(f), '.9g')
    return s if '.' in s or 'e' in s else s + '.0'

def vec(v): return 'vec2(' + ', '.join(number(x) for x in v) + ')'
def matrix(a):
    # GLSL matrix constructors take columns, not rows.
    a=sp.Matrix(a)
    return 'mat2(' + ', '.join(number(a[i,j]) for j in range(2) for i in range(2)) + ')'

def reduce(op, items):
    it=iter(items); out=next(it)
    for value in it: out=f'{op}({out}, {value})'
    return out

def polygon(p, vertices):
    lines=['float best = 3.402823466e38;', 'bool inside = true;']
    for i, (v,w) in enumerate(zip(vertices,vertices[1:]+vertices[:1])):
        e=w-v; den=e.dot(e)
        # Edges are calculated from rounded vertices in GLSL, like the FP64 reference.
        if np.array_equal(np.asarray(v,dtype=np.float32),np.asarray(w,dtype=np.float32)) or np.float32(float(den)) == 0:
            raise InputError('collapsed FP32 polygon edge')
        lines += [f'vec2 v{i} = {vec(v)};', f'vec2 e{i} = {vec(w)} - v{i};', f'vec2 w{i} = {p} - v{i};',
                  f'float t{i} = clamp(dot(w{i}, e{i}) / dot(e{i}, e{i}), 0.0, 1.0);',
                  f'best = min(best, length(w{i} - t{i} * e{i}));',
                  f'inside = inside && (e{i}.x * w{i}.y - e{i}.y * w{i}.x >= 0.0);']
    return '\n'.join(lines+['return inside ? -best : best;'])

def expr(e, p):
    if isinstance(e,HalfPlane): return f'(dot({p}, {vec(e.normal)}) - {number(e.offset)})'
    if isinstance(e,Disk): return f'(length({p} - {vec(e.center)}) - {number(e.radius)})'
    if isinstance(e,Pullback): return expr(e.child,f'({matrix(e.orthogonal)} * {p})')
    if isinstance(e,Combine): return reduce(e.op,[expr(c,p) for c in e.children])
    raise InputError('unsupported source leaf')

def base_functions(ast,prefix):
    if prefix:
        return [f'float seed(vec2 p) {{ return {expr(ast.seed,"p")}; }}', f'float base(vec2 p) {{ return {expr(ast.layer_zero,"p")}; }}']
    lines=[]
    for i,b in enumerate(ast.base):
        body=f'return length(p - {vec(b.center)}) - {number(b.radius)};' if isinstance(b,Circle) else polygon('p',b.vertices)
        lines.append(f'float primitive{i}(vec2 p) {{\n{body}\n}}')
    return lines+[f'float base(vec2 p) {{ return {reduce("min",[f"primitive{i}(p)" for i in range(len(ast.base))])}; }}']

def shader(ast,ir,prefix,folded):
    lines=base_functions(ast,prefix); n=ast.depth
    if not folded:
        k=len(ast.maps)
        leaves=sum(k**j for j in range(1,n+1)) if prefix else k**n
        if leaves>MAX_BASELINE_LEAVES: raise BudgetError('GLSL baseline expansion cap')
        # Functions form an acyclic call graph; each level visits all normalized maps.
        for j in range(1,n+1):
            prev='base' if j==1 else f'level{j-1}'
            items=[]
            for t in ast.maps:
                inv=t.inverse(); items.append(f'({number(t.scale)} * {prev}({matrix(inv.scale*inv.orthogonal)} * p + {vec(inv.translation)}))')
            lines.append(f'float level{j}(vec2 p) {{ return {reduce("min",items)}; }}')
        if prefix:
            result=reduce('min',['seed(p)']+[f'level{j}(p)' for j in range(1,n+1)])
            body=f'return {number(ast.output_scale)} * ({result});'
        else: body=f'return {"base" if n==0 else f"level{n}"}(p);'
    else:
        reader=NumberReader()
        def arr(x):return [reader.read(v) for v in x]
        def mat(x):return sp.Matrix([arr(row) for row in x])
        center=sp.zeros(2,1) if prefix else sp.Matrix(arr(ir['center']))
        steps=[]
        for f in ir['reflections']:
            m=mat(f['matrix']); A=m[:2,:2]; b=sp.zeros(2,1) if prefix else m[:2,2]; D=sp.eye(2)-A
            normal=next(D[:,i] for i in range(2) if D[:,i]!=sp.zeros(2,1))
            steps.append(f'if (dot(q - {vec(center)}, {vec(normal)}) * {number(f["side"])} < 0.0) q = {matrix(A)} * q + {vec(b)};')
        inv=ir['inverse']; steps.append(f'q = {matrix(mat(inv["matrix"]))} * q + {vec(arr(inv["translation"]))};')
        scale=reader.read(ir['scale']); body='vec2 q = p;\n'
        if prefix:
            body+='float result = seed(p);\nfloat scale = 1.0;\n'
            steps += [f'scale *= {number(scale)};', 'result = min(result, scale * base(q));']
        body+=f'for (int i = 0; i < {n}; ++i) {{\n'+'\n'.join(steps)+'\n}\n'
        if prefix: body+=f'return result * {number(ast.output_scale)};'
        else:
            body+='float result = base(q);\n'
            if ir['scale_mode']=='per_level':body+=f'for (int i = 0; i < {n}; ++i) result *= {number(scale)};\n'
            else:body+=f'result *= {number(scale**n)};\n'
            body+='return result;'
    return '#version 300 es\nprecision highp float;\nprecision highp int;\n'+'\n'.join(lines)+f'\nfloat field(vec2 p) {{\n{body}\n}}\n'

def generate(source, certificate, ir, policy=Policy()):
    """Return both shaders only after exact validation and IR reconstruction."""
    verdict=validate(source,json.dumps(certificate),policy)
    if not verdict.valid or verdict.certificate_hash!=digest(certificate): raise InputError('unverified certificate')
    prefix=certificate.get('rule_id')=='source_max_prefix_v1'
    ast=parse(source,policy) if prefix else load_json(source)
    expected=source_ir(ast,source,certificate) if prefix else _ir(ast,certificate)
    if ir!=expected: raise InputError('IR does not match verified source and certificate')
    return {name:shader(ast,ir,prefix,folded) for name,folded in [('baseline',False),('folded',True)]}
