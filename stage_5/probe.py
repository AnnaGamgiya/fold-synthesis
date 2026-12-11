"""Development WebGL2 probe: exact float bit readback, not a runtime benchmark."""
import json, subprocess, sys, tempfile
from pathlib import Path
from html.parser import HTMLParser
import numpy as np
from .codegen import generate
from stage_4.source_validator import parse
from stage_4.validator import Policy
from stage_3.source_ast import evaluate as source_naive
from stage_2.model import load_json
from stage_2.baseline import evaluate as naive
ROOT=Path(__file__).parent
MATRIX=ROOT.parent/'stage_4/results/anchor_filter/final_matrix'
ATOL=1e-5 # pre-run diagnostic threshold, not an accepted main-series tolerance
class Result(HTMLParser):
    def __init__(self):super().__init__();self.active=False;self.parts=[]
    def handle_starttag(self,tag,attrs):
        if tag=='pre' and ('id','result') in attrs:self.active=True
    def handle_endtag(self,tag):
        if tag=='pre':self.active=False
    def handle_data(self,data):
        if self.active:self.parts.append(data)

def run(name):
    d=MATRIX/name; r=json.loads((d/'report.json').read_text());source=(d/'original.json').read_text()
    shaders=generate(source,r['certificate'],r['optimized_ast']);p=ROOT/'results'/name;p.mkdir(exist_ok=True)
    for k,v in shaders.items():(p/(k+'.glsl')).write_text(v)
    pts=np.loadtxt(d/'points.csv',delimiter=',',skiprows=1,usecols=(0,1)); q=pts.astype(np.float32).astype(np.float64)
    prefix=r['certificate'].get('rule_id')=='source_max_prefix_v1'
    if prefix:
        ast=parse(source,Policy()); ref=np.concatenate([source_naive(ast,q[i:i+1000],scaled=True) for i in range(0,len(q),1000)])
    else:ref=naive(load_json(source),q)[0]
    data={'points':q.tolist(),'shaders':shaders}
    html='<!doctype html><meta charset="utf-8"><pre id="result">PENDING</pre><script>const DATA='+json.dumps(data).replace('</','<\\/')+';\n'+(ROOT/'webgl_probe.js').read_text()+'</script>'
    (p/'probe.html').write_text(html)
    cmd=['chromium','--headless','--no-sandbox','--disable-dev-shm-usage','--use-angle=swiftshader','--enable-unsafe-swiftshader','--dump-dom']
    with tempfile.TemporaryDirectory() as profile:
        try: proc=subprocess.run(cmd+['--user-data-dir='+profile,(p/'probe.html').resolve().as_uri()],capture_output=True,text=True,timeout=60)
        except subprocess.TimeoutExpired:
            (p/'summary.json').write_text(json.dumps({'id':name,'error':'browser timeout'}));return
    (p/'browser.log').write_text(proc.stderr)
    parser=Result();parser.feed(proc.stdout)
    try: result=json.loads(''.join(parser.parts))
    except Exception: result={'error':'no parseable result','exit':proc.returncode}
    (p/'raw.json').write_text(json.dumps(result,allow_nan=False))
    summary={'id':name,'points':len(q),'atol_diagnostic':ATOL,'bytes':{k:len(v.encode()) for k,v in shaders.items()},'metadata':result.get('metadata'),'errors':{}}
    vals={}
    for k in shaders:
        row=result.get('results',{}).get(k,{})
        if 'values' not in row:summary['errors'][k]=row.get('error',result.get('error','missing results'));continue
        vals[k]=np.asarray(row['values']); delta=np.abs(vals[k]-ref)
        summary[k]={'compile_link_ms':row['compile_link_ms'],'max_abs_fp64':float(delta.max()),'outside_atol':int((delta>ATOL).sum()),'sign_disagreements':int((((ref<0)!=(vals[k]<0))&(np.maximum(np.abs(ref),np.abs(vals[k]))>ATOL)).sum())}
    if len(vals)==2:
        delta=np.abs(vals['baseline']-vals['folded']);summary['pair_max_abs']=float(delta.max());summary['pair_outside_atol']=int((delta>ATOL).sum())
        np.savetxt(p/'comparison.csv',np.column_stack([pts,q,ref,vals['baseline'],vals['folded'],delta]),delimiter=',',header='original_x,original_y,fp32_x,fp32_y,fp64_reference,glsl_baseline,glsl_folded,abs_pair_error',comments='')
    (p/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:run(name)
