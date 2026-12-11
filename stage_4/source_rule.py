"""Bounded Stage 3 max-field search; proof checked independently, development only."""
import json
from dataclasses import asdict
import sympy as sp
from stage_2.model import clean
from stage_2.exact import eq, sign, BudgetError, InputError
from stage_3.source_ast import HalfPlane, Disk, Combine, Pullback
from .symmetry import Work, affine, key, groups, reflection
from .chambers import construct, shortest
from .certificate import mat
from .validator import Policy, digest
from .source_validator import parse, validate_source
from .source_ir import source_ir
from .cost import Weights


def estimate_source(ast, path_length, w):
    # Existing weights unchanged. Halfplane: 2 multiplies, add, subtract;
    # max uses the same scalar comparison proxy as min.
    def field(e):
        if isinstance(e,HalfPlane):return 4
        if isinstance(e,Disk):return w.circle
        if isinstance(e,Pullback):return w.inverse+field(e.child)
        if isinstance(e,Combine):return sum(map(field,e.children))+(len(e.children)-1)*w.minimum
        raise InputError('unknown field')
    n=ast.depth;k=len(ast.maps);c=field(ast.layer_zero);seed=field(ast.seed)
    leaves=sum(k**j for j in range(1,n+1));internal=sum((k**j-1)//(k-1) for j in range(1,n+1))
    # Separate naive prefix trees: each edge inverse and field scaling;
    # k-1 reductions per internal node; n prefix reductions; output scale.
    naive=seed+leaves*c+internal*(k*(w.inverse+w.scale)+(k-1)*w.minimum)+n*w.minimum+w.scale
    folded=seed+n*(path_length*w.reflection+w.inverse+2*w.scale+c+w.minimum)+w.scale
    return dict(raw_maps=k,unique_maps=k,depth=n,reflections=path_length,base=c,seed=seed,
                naive=naive,folded=folded,scale_mode='shared_prefix_per_level',
                naive_leaf_evaluations=leaves,folded_leaf_evaluations=n,
                profile='stage3_max_prefix_scalar_proxy_v1')


def synthesize_source(source, policy=Policy(), weights=Weights(), mode='production', work_limit=1000000):
    from .orchestrator import _report
    r=_report(source,policy,weights,mode,work_limit)
    r['versions']['source_rule']='source_max_prefix_v1'
    work=Work(min(work_limit,policy.work_cap) if type(work_limit) is int and work_limit>=0 else 0)
    def finish(reason,status='unchanged'):
        r.update(status=status,primary_reason=reason,reason_codes=[reason],budget={'limit':work.limit,'used':work.used})
        return r
    def discard(reason):
        d=r['discarded_candidates'];d[reason]=d.get(reason,0)+1
    def check(cert):
        verdict=validate_source(source,json.dumps(cert),policy,work.limit-work.used)
        work.used+=verdict.work
        if verdict.reason=='SEARCH_BUDGET_EXCEEDED':raise BudgetError('validation')
        return verdict
    try:
        if type(work_limit) is not int or work_limit<0 or mode not in ('production','research'):
            return finish('INVALID_INPUT','error')
        ast=parse(source,policy);centers=[t.translation for t in ast.maps]
        h=digest(json.loads(source));r.update(input_hash=h,depth=ast.depth,source_map_count=len(centers),unique_map_count=len({t.key() for t in ast.maps}))
        if not ast.depth:return finish('NO_BENEFIT')
        if len(centers)!=6 or len({key(v) for v in centers})!=6:return finish('SOURCE_RULE_OUT_OF_SCOPE')
        if policy.group_cap<6:return finish('GROUP_ORDER_OUT_OF_SCOPE')
        if not all(eq(t.scale,ast.maps[0].scale) for t in ast.maps):return finish('UNSUPPORTED_SIMILARITY')
        c=centers[0];norm=c.dot(c)
        if sign(norm)<=0:return finish('SOURCE_RULE_OUT_OF_SCOPE')
        def basis(v):return v.row_join(sp.Matrix([-v[1],v[0]]))
        # Infer isometries from the orbit of the branch centers. Enumerate
        # both orientations for each image of one nonzero center.
        C={key(v) for v in centers};G={}
        for b in centers:
            for side in (-1,1):
                work.tick()
                if not eq(b.dot(b),norm):continue
                O=clean(basis(b)*sp.diag(1,side)*basis(c).inv())
                if {key(clean(O*v)) for v in centers}==C:
                    g=affine(O,sp.zeros(2,1));G[key(g)]=g
        axes=tuple(g for g in G.values() if reflection(g))
        gs,outside=groups(axes,work,cap=policy.group_cap)
        r['candidate_counts'].update(reflections=len(axes),groups=len(gs),certificates=0)
        if outside:r['discarded_candidates']['GROUP_ORDER_OUT_OF_SCOPE']=outside
        valid=[]
        for group in sorted(gs,key=lambda g:tuple(map(key,g))):
            work.tick();r['groups_examined']+=1
            if len(group)!=6:continue
            ch=construct(group,work)
            if ch is None:continue
            for ref,t in enumerate(ast.maps):
                work.tick();sig=tuple(sign(n.dot(t.translation-ch.center)) for n in ch.normals)
                if sig not in ch.signatures:continue
                target=ch.signatures.index(sig);path=shortest(ch,target,work)
                if path is None or len(path)>policy.path_cap:continue
                cert=dict(rule_id='source_max_prefix_v1',source_hash=h,policy_hash=policy.digest(),reference=ref,group=[mat(g[:2,:2]) for g in ch.group],folds=[dict(matrix=mat(ch.axes[j][:2,:2]),side=sig[j]) for j in path])
                r['candidate_counts']['certificates']+=1
                verdict=check(cert)
                if verdict.valid:
                    est=estimate_source(ast,len(path),weights)
                    valid.append((est['folded'],digest(cert),cert,est))
                else:discard(verdict.reason)
        r['search_exhausted']=True
        if not valid:return finish('SOURCE_RULE_UNPROVEN')
        _,_,cert,est=min(valid,key=lambda v:v[:2])
        verdict=check(cert)
        if not verdict.valid or verdict.certificate_hash!=digest(cert):return finish('CERTIFICATE_INVALID')
        r.update(certificate=cert,certificate_hash=verdict.certificate_hash,cost_estimate=est,
                 guarantees=['FOLDABLE','EQUIVALENT_TO_SOURCE','FIELD_MATCH_CERTIFIED'])
        # Field equality is certified, not true SDF. No production rewrite.
        if est['folded']>=est['naive'] and mode=='production':return finish('NOT_PROFITABLE')
        r['development_ir']=source_ir(ast,source,cert)
        return finish('NOT_PROFITABLE' if est['folded']>=est['naive'] else 'DEVELOPMENT_IR_ONLY')
    except BudgetError:
        r.update(search_exhausted=False,certificate=None,certificate_hash=None,guarantees=[],development_ir=None,cost_estimate=None)
        return finish('SEARCH_BUDGET_EXCEEDED')
    except (InputError,ValueError,TypeError,KeyError,IndexError,RecursionError):
        r.update(certificate=None,certificate_hash=None,guarantees=[],development_ir=None,cost_estimate=None)
        return finish('INVALID_INPUT','error')
    except Exception as e:
        r.update(certificate=None,certificate_hash=None,guarantees=[],development_ir=None,cost_estimate=None,internal_error=type(e).__name__+': '+str(e))
        return finish('INTERNAL_ERROR','error')
