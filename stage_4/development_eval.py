"""FP64 development interpreter of a freshly revalidated Stage 4 certificate.
Never execute an externally supplied development IR as trusted code.
"""
import json
import numpy as np
import sympy as sp
from stage_2.exact import NumberReader, InputError
from stage_2.model import load_json
from stage_2.baseline import points64, fp, prepare, primitive_field
from .validator import validate, Policy, digest
from .orchestrator import _ir


def evaluate(source, certificate, ir, points, policy=Policy(), *, scaled=False):
    if isinstance(certificate,dict) and certificate.get('rule_id')=='source_max_prefix_v1':
        from .source_ir import evaluate_source
        return evaluate_source(source,certificate,ir,points,policy,scaled)
    verdict=validate(source,json.dumps(certificate),policy)
    if not verdict.valid or verdict.certificate_hash!=digest(certificate): raise InputError('unverified certificate')
    ast=load_json(source)
    if ir!=_ir(ast,certificate): raise InputError('IR does not match verified source and certificate')
    reader=NumberReader()
    def array(a): return fp([reader.read(v) for v in a])
    def matrix(a): return fp([array(row) for row in a])
    q=points64(points).copy(); center=array(ir['center']); base=prepare(ast.base)
    transforms=[]
    for r in ir['reflections']:
        G=matrix(r['matrix']); A=G[:2,:2]; b=G[:2,2]; M=np.eye(2)-A
        # Match the exact choice of the first nonzero column, not a float tolerance.
        exact=sp.Matrix([[reader.read(v) for v in row] for row in r['matrix']])
        E=sp.eye(2)-exact[:2,:2]; i=next(i for i in range(2) if E[:,i]!=sp.zeros(2,1))
        transforms.append((A,b,M[:,i],r['side']))
    A=matrix(ir['inverse']['matrix']); b=array(ir['inverse']['translation']); scale=float(reader.read(ir['scale']))
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        for _ in range(ir['depth']):
            for R,t,n,side in transforms:
                mask=((q-center)@n)*side<0
                q[mask]=q[mask]@R.T+t
            q=q@A.T+b
        out=primitive_field(q,base[0])
        for leaf in base[1:]: np.minimum(out,primitive_field(q,leaf),out=out)
        if ir['scale_mode']=='per_level':
            for _ in range(ir['depth']): out*=scale
        else: out*=scale**ir['depth']
    if not np.all(np.isfinite(out)): raise InputError('nonfinite field')
    return out
