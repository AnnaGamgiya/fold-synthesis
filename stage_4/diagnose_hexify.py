"""Diagnostic-only timing of unguarded internals. Use an external timeout; never authorize a rewrite from this script. Not a production benchmark."""
import json,time,collections
from stage_2.fixtures import cases
import stage_4.orchestrator as o
stats=collections.defaultdict(lambda:[0,0.])
for name in ['load_json','propose','anchors','catalogue','candidates','groups','construct','orbit_matches','shortest','spatial_ok','export','validate','rank_validated']:
 f=getattr(o,name)
 def wrap(*a,_f=f,_n=name,**kw):
  t=time.monotonic()
  try:return _f(*a,**kw)
  finally:
   dt=time.monotonic()-t; stats[_n][0]+=1; stats[_n][1]+=dt
   if dt>.5: print(_n,round(dt,3), dict(stats),flush=True)
 setattr(o,name,wrap)
t=time.monotonic(); r=o.synthesize(json.dumps(cases()['hexify'])); print('DONE',time.monotonic()-t, r['primary_reason'],r['groups_examined'],r['candidate_counts'], dict(stats),flush=True)
