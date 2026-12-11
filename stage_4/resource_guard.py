"""Linux process guard for independent validation. No rewrite on worker failure."""
from dataclasses import dataclass, asdict
import json, subprocess, sys, os

@dataclass(frozen=True)
class Limits:
    seconds: float = 60
    memory_bytes: int = 1024**3
    input_bytes: int = 2_000_000
    def __post_init__(self):
        import math
        if not isinstance(self.seconds,(int,float)) or not math.isfinite(self.seconds) or self.seconds<=0: raise ValueError('seconds')
        if type(self.memory_bytes) is not int or self.memory_bytes<=0 or type(self.input_bytes) is not int or self.input_bytes<=0: raise ValueError('limits')

def guarded_validate(source, certificate, policy=None, limits=Limits()):
    from .validator import Policy, Result
    if policy is None: policy=Policy()
    if sys.platform!='linux': return Result(False,'RESOURCE_GUARD_UNAVAILABLE',0)
    if type(source) is not str or type(certificate) is not str: return Result(False,'CERTIFICATE_INVALID',0)
    if len(source.encode())+len(certificate.encode())>limits.input_bytes: return Result(False,'SEARCH_BUDGET_EXCEEDED',0)
    payload=json.dumps({'source':source,'certificate':certificate,'policy':asdict(policy)})
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    try:
        proc=subprocess.run([sys.executable,'-m','stage_4.resource_guard',str(limits.memory_bytes)],input=payload,text=True,capture_output=True,timeout=limits.seconds,env=env)
        if proc.returncode!=0: return Result(False,'RESOURCE_WORKER_FAILED',0)
        return Result(**json.loads(proc.stdout))
    except subprocess.TimeoutExpired: return Result(False,'SEARCH_BUDGET_EXCEEDED: WALL_TIME',0)
    except (OSError,ValueError,TypeError): return Result(False,'RESOURCE_WORKER_FAILED',0)

def main():
    import resource
    cap=int(sys.argv[1]); _,hard=resource.getrlimit(resource.RLIMIT_AS)
    if hard!=resource.RLIM_INFINITY: cap=min(cap,hard)
    resource.setrlimit(resource.RLIMIT_AS,(cap,cap))
    from .validator import validate,Policy
    req=json.load(sys.stdin)
    r=validate(req['source'],req['certificate'],Policy(**req['policy']))
    print(json.dumps(asdict(r)))

if __name__=='__main__': main()
