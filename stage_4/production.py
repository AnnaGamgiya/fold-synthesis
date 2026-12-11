"""Atomic root rewrite. Public compile_source runs the entire transaction in one guarded worker."""
import json
from dataclasses import asdict
from .validator import Policy, validate, digest
from .cost import Weights, estimate
from .resource_guard import Limits


def _unchanged(r, reason=None):
    r.update(output_source=r['original_source'], optimized_ast=None, production_release=False)
    if reason is not None:
        r.update(status='unchanged', primary_reason=reason, reason_codes=[reason],
                 certificate=None, certificate_hash=None, guarantees=[], development_ir=None,
                 cost_estimate=None)
    return r


def _compile_worker(source, policy, weights, mode, work_limit):
    from .orchestrator import synthesize, _ir
    from .source_ir import source_ir
    from .source_validator import parse
    from .source_rule import estimate_source
    from stage_2.model import load_json
    from stage_2.exact import BudgetError
    r=synthesize(source,policy,weights,mode,work_limit)
    r['versions']['rewrite']='stage4_root_rewrite_v1'
    _unchanged(r)
    ir=r['development_ir']; c=r['certificate']
    if ir is None: return r
    try:
        if not r['search_exhausted'] or r['primary_reason'] not in ('DEVELOPMENT_IR_ONLY','NOT_PROFITABLE'):
            return _unchanged(r,'CERTIFICATE_INVALID')
        if not c or r['certificate_hash']!=digest(c) or c['policy_hash']!=policy.digest():
            return _unchanged(r,'CERTIFICATE_INVALID')
        remaining=min(work_limit,policy.work_cap)-r['budget']['used']
        if remaining<0: raise BudgetError('global work budget')
        verdict=validate(source,json.dumps(c),policy,runtime_work_cap=remaining)
        r['budget']['used']+=verdict.work
        if verdict.reason=='SEARCH_BUDGET_EXCEEDED' or verdict.work>remaining: raise BudgetError('global work budget')
        if not verdict.valid or verdict.certificate_hash!=digest(c): return _unchanged(r,'CERTIFICATE_INVALID')
        if c.get('rule_id')=='source_max_prefix_v1':
            ast=parse(source,policy); expected=source_ir(ast,source,c)
            cost=estimate_source(ast,len(c['folds']),weights)
        else:
            ast=load_json(source); expected=_ir(ast,c)
            cost=asdict(estimate(ast,len(c['reflection_sequence']),weights,c['replacement_ast']['scale_mode']))
        if (ir!=expected or r['cost_estimate']!=cost or expected['source_hash']!=r['input_hash'] or
            expected['certificate_hash']!=verdict.certificate_hash or
            set(r['guarantees'])!={'FOLDABLE','EQUIVALENT_TO_SOURCE','FIELD_MATCH_CERTIFIED'}):
            return _unchanged(r,'CERTIFICATE_INVALID')
        profitable=cost['folded']<cost['naive']
        if not profitable and mode=='production': return _unchanged(r,'NOT_PROFITABLE')
        # Only commit after all checks, keeping original bytes separately.
        serialized=json.dumps(expected,sort_keys=True,separators=(',',':'),allow_nan=False)
        if json.loads(serialized)!=expected: return _unchanged(r,'CERTIFICATE_INVALID')
        r.update(status='optimized',primary_reason=None if profitable else 'NOT_PROFITABLE',
                 reason_codes=[] if profitable else ['NOT_PROFITABLE'],output_source=serialized,
                 optimized_ast=expected,production_release=(mode=='production'))
        return r
    except BudgetError:
        r['search_exhausted']=False
        r['budget']['used']=min(r['budget']['used'],r['budget']['limit'])
        return _unchanged(r,'SEARCH_BUDGET_EXCEEDED')
    except Exception as e:
        r['internal_error']=type(e).__name__+': '+str(e)
        return _unchanged(r,'CERTIFICATE_INVALID')


def compile_source(source, *, policy=Policy(), weights=Weights(), mode='production', work_limit=1000000, limits=Limits()):
    from .pipeline_guard import guarded_synthesize
    return guarded_synthesize(source,policy=policy,weights=weights,mode=mode,work_limit=work_limit,limits=limits,rewrite=True)


def render_report(r):
    """Markdown view of the same machine-readable report (no inferred claims)."""
    lines=['# Fold Synthesis — compile report','',f"Status: {r['status']}",f"Reason: {r['primary_reason'] or 'OK'}",
           f"Input hash: {r['input_hash']}",f"Certificate hash: {r['certificate_hash']}",
           f"Guarantees: {', '.join(r['guarantees']) or 'none'}",f"True SDF: {r['true_sdf_status']}",
           f"Search exhausted: {r['search_exhausted']}",f"Work: {r['budget']['used']} / {r['budget']['limit']}",
           f"Production release: {r['production_release']}"]
    if r['cost_estimate']: lines += [f"Scalar proxy: {r['cost_estimate']['naive']} -> {r['cost_estimate']['folded']}"]
    return '\n'.join(lines)+'\n'


def main():
    """Write a new complete bundle atomically; never overwrite the input or an existing bundle."""
    import argparse, os, tempfile, shutil
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('output');p.add_argument('--mode',choices=['production','research'],default='production');args=p.parse_args()
    src=Path(args.source);dest=Path(args.output)
    if dest.exists():p.error('output directory already exists')
    with src.open('rb') as f: data=f.read(Limits().input_bytes+1)
    if len(data)>Limits().input_bytes:p.error('input exceeds byte limit')
    source=data.decode('utf-8');r=compile_source(source,mode=args.mode)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='.fold-',dir=dest.parent))
    try:
        files=['original.json','output.json','report.json','report.md']
        if r['certificate'] is not None:files.append('certificate.json')
        r['output_files']=files
        (tmp/'original.json').write_bytes(data)
        (tmp/'output.json').write_bytes(r['output_source'].encode('utf-8'))
        (tmp/'report.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
        (tmp/'report.md').write_text(render_report(r))
        if r['certificate'] is not None:(tmp/'certificate.json').write_text(json.dumps(r['certificate'],indent=2)+'\n')
        if dest.exists():raise FileExistsError(dest)
        os.rename(tmp,dest)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    print(render_report(r),end='')

if __name__=='__main__':main()
