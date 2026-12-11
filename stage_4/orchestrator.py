"""Bounded end-to-end Stage 1 search. Development IR, not a released production optimizer."""
from dataclasses import asdict
import json
from .validator import Policy, validate, digest
from .symmetry import Work, anchors, catalogue, candidates, groups, orbit_matches, key, orbit_anchor_filter
from .envelopes import propose
from .chambers import construct, shortest
from .spatial import spatial_ok
from .certificate import export, mat, vector, number, shape
from .cost import Weights, rank_validated
from stage_2.model import load_json, MAX_FILE
from stage_2.exact import BudgetError, InputError, eq


def _report(source, policy, weights, mode, work_limit):
    return dict(schema_version=1, status='unchanged', primary_reason=None, reason_codes=[],
                guarantees=[], true_sdf_status='unknown', input_hash=None, node_path=[], depth=None,
                source_map_count=None, unique_map_count=None, candidate_counts={}, groups_examined=0,
                search_exhausted=False, budget={'limit':work_limit,'used':0}, certificate=None,
                certificate_hash=None, cost_estimate=None, numeric_validation=None, output_files=[],
                versions={'pipeline':'stage4_development_v1'}, discarded_candidates={},
                mode=mode, policy_hash=policy.digest(), weights=asdict(weights),
                original_source=source, development_ir=None, production_release=False)


def _ir(ast,c):
    # Called only after independently validating the exact certificate and source.
    t=next(t for t in ast.maps if t.id==c['reference_id']); inv=t.inverse()
    return dict(type='FoldedRecursiveMin', schema_version=1, source_hash=ast.digest(),
                certificate_hash=digest(c), depth=ast.depth, scale=number(t.scale),
                scale_mode=c['replacement_ast']['scale_mode'], base=[shape(p) for p in ast.base],
                inverse={'matrix':mat(inv.scale*inv.orthogonal),'translation':vector(inv.translation)},
                center=c['center'], reflections=[{'matrix':c['group'][i],
                  'side':c['sign_vectors'][c['target_chamber']][c['generators'].index(i)]}
                  for i in c['reflection_sequence']])


def synthesize(source, policy=Policy(), weights=Weights(), mode='production', work_limit=1000000):
    """Internal worker; public untrusted entry point is guarded_synthesize.

    'production' selects the cost policy, not permission to release this development IR.
    A failure never returns an IR. A partial search never returns a winner.
    """
    r=_report(source,policy,weights,mode,work_limit); work=Work(min(work_limit,policy.work_cap) if type(work_limit) is int and work_limit>=0 else 0)
    def finish(reason,status='unchanged'):
        r.update(status=status,primary_reason=reason,reason_codes=[reason] if reason else [],
                 budget={'limit':work.limit,'used':work.used})
        return r
    def discard(reason):
        d=r['discarded_candidates']; d[reason]=d.get(reason,0)+1
    try:
        if type(work_limit) is not int or work_limit<0 or mode not in ('production','research'):
            return finish('INVALID_INPUT','error')
        if type(source) is not str: return finish('INVALID_INPUT','error')
        if len(source.encode())>MAX_FILE: raise BudgetError('JSON byte limit')
        raw=json.loads(source)
        if isinstance(raw,dict) and raw.get('schema')=='stage3_source_v1':
            from .source_rule import synthesize_source
            return synthesize_source(source,policy,weights,mode,work_limit)
        ast=load_json(source)
        r.update(input_hash=ast.digest(),depth=ast.depth,source_map_count=ast.raw_map_count,unique_map_count=len(ast.maps))
        if not ast.depth or len(ast.maps)<2: return finish('NO_BENEFIT')
        if not all(eq(t.scale,ast.maps[0].scale) for t in ast.maps): return finish('UNSUPPORTED_SIMILARITY')
        env=propose(ast,work,cap=policy.vertex_cap)
        if not env: return finish('RECURSION_INVARIANT_UNPROVEN')
        hints=[e.levels[0].center for e in env if hasattr(e.levels[0],'center')]
        A=anchors(ast,hints); J=catalogue(ast.base,A,work); R=candidates(ast,A,J,work)
        r['candidate_counts'].update(anchors=len(A),catalogue=len(J),reflections=len(R),envelopes=len(env),certificates=0)
        r['versions']['candidate_filter']='orbit_anchor_v1'
        R=orbit_anchor_filter(ast,R,work)
        r['candidate_counts']['reflections_after_filter']=len(R)
        r['discarded_candidates']['ORBIT_ANCHOR_MISMATCH']=r['candidate_counts']['reflections']-len(R)
        Gs,outside=groups(R,work,cap=policy.group_cap)
        if outside:r['discarded_candidates']['GROUP_ORDER_OUT_OF_SCOPE']=outside
        valid=[]; far='NO_SYMMETRY'; progress=0
        def advance(n,reason):
            nonlocal far,progress
            if n>progress: progress,far=n,reason
        for G in sorted(Gs,key=lambda g:(len(g),tuple(map(key,g)))):
            work.tick(); r['groups_examined']+=1
            ch=construct(G,work)
            if ch is None: discard('FUNDAMENTAL_REGION_UNPROVEN'); advance(1,'FUNDAMENTAL_REGION_UNPROVEN'); continue
            for ref in range(len(ast.maps)):
                if orbit_matches(ast,ch.group,ref,work) is None:
                    discard('MAP_CORRESPONDENCE_FAILED'); advance(2,'MAP_CORRESPONDENCE_FAILED'); continue
                for target in range(len(ch.signatures)):
                    path=shortest(ch,target,work)
                    if path is None or len(path)>policy.path_cap:
                        discard('FUNDAMENTAL_REGION_UNPROVEN'); advance(3,'FUNDAMENTAL_REGION_UNPROVEN'); continue
                    for e in env:
                        work.tick()
                        if not spatial_ok(ast,ch,ref,target,e,work):
                            discard('SPATIAL_CONTAINMENT_FAILED'); advance(4,'SPATIAL_CONTAINMENT_FAILED'); continue
                        cert=export(ast,ch,ref,target,path,e,work,policy)
                        r['candidate_counts']['certificates']+=1
                        verdict=validate(source,json.dumps(cert),policy,runtime_work_cap=work.limit-work.used)
                        # Account for the independent check, including rejected witnesses.
                        if work.used+verdict.work>work.limit:
                            work.used=work.limit
                            raise BudgetError('global work budget')
                        work.used+=verdict.work
                        if not verdict.valid:
                            discard(verdict.reason)
                            if verdict.reason=='SEARCH_BUDGET_EXCEEDED': raise BudgetError('validation work budget')
                            return finish('CERTIFICATE_INVALID','unchanged')
                        valid.append((cert,verdict))
        r['search_exhausted']=True
        if not valid: return finish(far)
        status,cert,est=rank_validated(ast,valid,weights,mode='research')
        if status not in ('OK','NOT_PROFITABLE'): return finish(status)
        # Bind the winner again, before constructing the replacement node.
        verdict=validate(source,json.dumps(cert),policy,runtime_work_cap=work.limit-work.used)
        if work.used+verdict.work>work.limit:
            work.used=work.limit
            raise BudgetError('global work budget')
        work.used+=verdict.work
        if verdict.reason=='SEARCH_BUDGET_EXCEEDED': raise BudgetError('validation work budget')
        if not verdict.valid or verdict.certificate_hash!=digest(cert) or cert['policy_hash']!=policy.digest():
            return finish('CERTIFICATE_INVALID')
        r.update(certificate=cert,certificate_hash=verdict.certificate_hash,cost_estimate=asdict(est),
                 guarantees=['FOLDABLE','EQUIVALENT_TO_SOURCE','FIELD_MATCH_CERTIFIED'])
        if status=='NOT_PROFITABLE' and mode=='production': return finish(status)
        r['development_ir']=_ir(ast,cert)
        # No production rewrite until all Stage 4 gates are closed.
        return finish('NOT_PROFITABLE' if status=='NOT_PROFITABLE' else 'DEVELOPMENT_IR_ONLY')
    except BudgetError:
        r.update(search_exhausted=False,certificate=None,certificate_hash=None,guarantees=[],development_ir=None,cost_estimate=None)
        return finish('SEARCH_BUDGET_EXCEEDED')
    except (InputError,json.JSONDecodeError) as e:
        code='UNSUPPORTED_OPERATION' if 'UNSUPPORTED_OPERATION' in str(e) else 'NON_UNIFORM_SCALE' if 'NON_UNIFORM_SCALE' in str(e) else 'INVALID_INPUT'
        return finish(code,'error')
    except Exception as e:
        r.update(certificate=None,certificate_hash=None,guarantees=[],development_ir=None,cost_estimate=None)
        r['internal_error']=type(e).__name__+': '+str(e)
        return finish('INTERNAL_ERROR','error')
