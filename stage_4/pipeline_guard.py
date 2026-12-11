"""Whole pipeline in one bounded Linux worker; no nested subprocesses."""
import json, os, sys, subprocess
from dataclasses import asdict
from .resource_guard import Limits


def guarded_synthesize(source, *, policy=None, weights=None, mode='production', work_limit=1000000, limits=Limits(), rewrite=False):
    from .validator import Policy
    from .cost import Weights
    from .orchestrator import _report
    policy=Policy() if policy is None else policy; weights=Weights() if weights is None else weights
    def fail(reason):
        r=_report(source,policy,weights,mode,work_limit); r.update(primary_reason=reason,reason_codes=[reason]);
        if rewrite:r.update(output_source=source,optimized_ast=None)
        return r
    if sys.platform!='linux': return fail('RESOURCE_GUARD_UNAVAILABLE')
    if type(source) is not str: return fail('INVALID_INPUT')
    if len(source.encode())>limits.input_bytes: return fail('SEARCH_BUDGET_EXCEEDED')
    req=dict(source=source,policy=asdict(policy),weights=asdict(weights),mode=mode,work_limit=work_limit,rewrite=rewrite)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    try:
        p=subprocess.run([sys.executable,'-m','stage_4.pipeline_guard',str(limits.memory_bytes)],
                         input=json.dumps(req),text=True,capture_output=True,timeout=limits.seconds,env=env)
        if p.returncode: return fail('RESOURCE_WORKER_FAILED')
        return json.loads(p.stdout)
    except subprocess.TimeoutExpired: return fail('SEARCH_BUDGET_EXCEEDED: WALL_TIME')
    except (OSError,ValueError,TypeError): return fail('RESOURCE_WORKER_FAILED')


def main():
    import resource
    cap=int(sys.argv[1]); _,hard=resource.getrlimit(resource.RLIMIT_AS)
    if hard!=resource.RLIM_INFINITY: cap=min(cap,hard)
    resource.setrlimit(resource.RLIMIT_AS,(cap,cap))
    from .validator import Policy
    from .cost import Weights
    from .orchestrator import synthesize
    req=json.load(sys.stdin)
    req['policy']=Policy(**req['policy']); req['weights']=Weights(**req['weights'])
    rewrite=req.pop('rewrite',False)
    if rewrite:
        from .production import _compile_worker
        result=_compile_worker(**req)
    else:result=synthesize(**req)
    print(json.dumps(result,allow_nan=False))

if __name__=='__main__': main()
