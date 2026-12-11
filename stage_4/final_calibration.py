"""Development resource/cost calibration; analytical weights retained.
No timings of the field evaluation and no changes to Stage 7 experimental limits.
"""
import json,time,platform,sys
from pathlib import Path
from dataclasses import asdict
from .integration_fixtures import all_cases
from .production import compile_source
from .validator import Policy
from .resource_guard import Limits
from .cost import Weights

ROOT=Path(__file__).parent/'results'

def main():
    sources={x['id']:x['source'] for x in all_cases()}; rows=[]
    def probe(name,case,expected,**kwargs):
        start=time.monotonic();r=compile_source(sources[case],**kwargs);elapsed=time.monotonic()-start
        optimized=r['status']=='optimized'; safe=optimized or (r['output_source']==sources[case] and r['optimized_ast'] is None and not r['production_release'])
        item=dict(probe=name,case=case,expected=expected,status=r['status'],reason=r['primary_reason'],passed=bool(safe and (optimized if expected=='optimized' else not optimized)),wall_s=elapsed,work=r['budget'],cost=r['cost_estimate'],parameters={k:asdict(v) if k in ('policy','weights','limits') else v for k,v in kwargs.items()})
        rows.append(item);print(json.dumps(item,allow_nan=False),flush=True);return r
    for case in ('P01','P04_full'):
        base=probe('default',case,'optimized');cap=base['budget']['used']
        probe('work_exact',case,'optimized',work_limit=cap)
        probe('work_minus_one',case,'unchanged',work_limit=cap-1)
    probe('group_5','P04_full','unchanged',policy=Policy(group_cap=5))
    probe('group_6','P04_full','optimized',policy=Policy(group_cap=6))
    probe('path_2','P04_full','unchanged',policy=Policy(path_cap=2))
    probe('path_3','P04_full','optimized',policy=Policy(path_cap=3))
    # Hull cap applies to unique INPUT points (8 for the P01 transformed box),
    # not just the 4 output vertices. Initial mistaken hypothesis is retained in logs.
    for cap in (3,4,5,6,7):
        probe('vertex_'+str(cap),'P01','unchanged',policy=Policy(vertex_cap=cap))
    probe('vertex_8','P01','optimized',policy=Policy(vertex_cap=8))
    probe('time_1ms','P01','unchanged',limits=Limits(seconds=.001))
    probe('memory_8MiB','P01','unchanged',limits=Limits(memory_bytes=8*1024**2))
    probe('memory_256MiB','P01','optimized',limits=Limits(memory_bytes=256*1024**2))
    probe('input_1byte','P01','unchanged',limits=Limits(input_bytes=1))
    probe('reflection_weight_1','P01','optimized',weights=Weights(reflection=1))
    probe('reflection_weight_100','P01','unchanged',weights=Weights(reflection=100))
    probe('reflection_weight_100_research','P01','optimized',weights=Weights(reflection=100),mode='research')
    out=dict(scope='Stage 4 development; wall time includes worker startup, concurrent load possible; not throughput or GPU benchmark',python=sys.version,platform=platform.platform(),defaults=dict(policy=asdict(Policy()),limits=asdict(Limits()),weights=asdict(Weights())),rows=rows)
    (ROOT/'final_resource_calibration.json').write_text(json.dumps(out,indent=2,allow_nan=False));print('passed',sum(r['passed'] for r in rows),'of',len(rows))
    if not all(r['passed'] for r in rows):raise SystemExit(1)
if __name__=='__main__':main()
