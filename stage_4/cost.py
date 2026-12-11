"""Provisional scalar-operation proxy, not a timing prediction or rewrite authority."""
from dataclasses import dataclass, asdict
import json
from stage_2.model import Circle, Polygon
from stage_2.exact import eq

@dataclass(frozen=True)
class Weights:
    circle: int = 7
    polygon_edge: int = 20
    minimum: int = 1
    boolean_and: int = 1
    polygon_finish: int = 2
    inverse: int = 8
    reflection: int = 11
    scale: int = 1
    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in asdict(self).values()):
            raise ValueError('weights must be positive integers')

@dataclass(frozen=True)
class Estimate:
    raw_maps: int
    unique_maps: int
    depth: int
    reflections: int
    base: int
    naive: int
    folded: int
    scale_mode: str
    @property
    def profitable(self): return self.folded < self.naive


def estimate(ast, path_length, weights=Weights(), scale_mode='per_level'):
    if type(path_length) is not int or path_length < 0: raise ValueError('path length')
    if scale_mode not in ('per_level','factored_constant_power'): raise ValueError('scale mode')
    k,n=len(ast.maps),ast.depth
    if not k or not ast.base or not all(eq(t.scale,ast.maps[0].scale) for t in ast.maps):
        raise ValueError('uniform scale required')
    w=weights; c0=(len(ast.base)-1)*w.minimum
    for p in ast.base:
        if isinstance(p,Circle): c0+=w.circle
        elif isinstance(p,Polygon):
            m=len(p.vertices); c0+=m*w.polygon_edge+(m-1)*(w.minimum+w.boolean_and)+w.polygon_finish
        else: raise ValueError('unsupported primitive')
    leaves=k**n; internal=n if k==1 else (leaves-1)//(k-1)
    per=w.scale if scale_mode=='per_level' else 0
    final=w.scale if scale_mode=='factored_constant_power' and n else 0
    return Estimate(ast.raw_map_count,k,n,path_length,c0,
        leaves*c0+internal*(k*w.inverse+(k-1)*w.minimum+per)+final,
        c0+n*(path_length*w.reflection+w.inverse+per)+final,scale_mode)


def rank_validated(ast, candidates, weights=Weights(), mode='production', scale_mode='per_level'):
    """Inputs are (certificate, validation result) from trusted caller, not wire flags.
    Caller must independently validate and bind source/policy; no rewrite here.
    """
    from .validator import digest
    from stage_2.exact import NumberReader, canonical
    if mode not in ('production','research'): raise ValueError('mode')
    valid=[]
    for c,r in candidates:
        if not r.valid or r.certificate_hash != digest(c) or c['input_hash'] != ast.digest():
            return 'CERTIFICATE_INVALID',None,None
        if c['replacement_ast']['scale_mode'] != scale_mode:
            return 'COST_PROFILE_MISMATCH',None,None
        e=estimate(ast,len(c['reflection_sequence']),weights,scale_mode)
        reader=NumberReader()
        matrices=[tuple(canonical(reader.read(v)) for row in g for v in row) for g in c['group']]
        key=(e.folded,tuple(sorted(matrices)),c['reference_id'],tuple(c['sign_vectors'][c['target_chamber']]),
             tuple(matrices[i] for i in c['reflection_sequence']),json.dumps(c['spatial_proof'],sort_keys=True),digest(c))
        valid.append((key,c,e))
    if not valid: return 'NO_VALID_CANDIDATE',None,None
    if ast.depth==0 or len(ast.maps)==1: return 'NO_BENEFIT',None,None
    _,c,e=min(valid,key=lambda item:item[0])
    if not e.profitable: return 'NOT_PROFITABLE',c if mode=='research' else None,e
    return 'OK',c,e
