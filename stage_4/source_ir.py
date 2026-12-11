"""Development IR and FP64 evaluation for the independently certified prefix rule."""
import json
import numpy as np
import sympy as sp
from stage_2.exact import NumberReader, InputError, sign
from stage_2.baseline import points64, fp
from stage_3.source_ast import prepare
from .validator import Policy,digest
from .source_validator import parse,validate_source

def source_ir(ast,source,certificate):
    # Reconstructed from the checked source and certificate, never from an
    # untrusted replacement supplied by a caller.
    from .certificate import mat,vector,number
    t=ast.maps[certificate['reference']]; inv=t.inverse(); raw=json.loads(source)
    return dict(type='FoldedPrefixRecursiveMin',schema_version=1,
                source_hash=digest(raw),certificate_hash=digest(certificate),
                depth=ast.depth,seed=raw['seed'],layer_zero=raw['layer_zero'],
                inverse={'matrix':mat(inv.scale*inv.orthogonal),'translation':vector(inv.translation)},
                reflections=certificate['folds'],scale=number(t.scale),
                output_scale=number(ast.output_scale))


def evaluate_source(source,certificate,ir,points,policy=Policy(),scaled=False):
    verdict=validate_source(source,json.dumps(certificate),policy)
    if not verdict.valid:raise InputError(verdict.reason)
    ast=parse(source,policy)
    if ir!=source_ir(ast,source,certificate):raise InputError('IR does not match verified source and certificate')
    reader=NumberReader()
    def matrix(rows):return sp.Matrix([[reader.read(v) for v in row] for row in rows])
    q=points64(points).copy();out=prepare(ast.seed)(q);leaf=prepare(ast.layer_zero)
    A=fp(matrix(ir['inverse']['matrix']));b=fp([reader.read(v) for v in ir['inverse']['translation']]);s=float(reader.read(ir['scale']));scale=1.
    folds=[]
    for f in ir['reflections']:
        M=matrix(f['matrix']);D=sp.eye(2)-M;n=next(D[:,i] for i in range(2) if any(sign(v)!=0 for v in D[:,i]));folds.append((fp(M),fp(n).reshape(2),f['side']))
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        for _ in range(ir['depth']):
            for M,n,side in folds:
                mask=(q@n)*side<0;q[mask]=q[mask]@M.T
            q=q@A.T+b;scale*=s;np.minimum(out,scale*leaf(q),out=out)
        if scaled:out*=float(reader.read(ir['output_scale']))
    if not np.all(np.isfinite(out)):raise InputError('nonfinite field')
    return out
