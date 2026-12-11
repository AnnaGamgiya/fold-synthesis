"""Development FP32 validation of the 21 not-yet-executed Stage 4 configurations."""
import json, hashlib, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from .codegen import generate
from .probe import ROOT,MATRIX,ATOL
from stage_4.source_validator import parse
from stage_4.validator import Policy
from stage_3.source_ast import evaluate as source_naive
from stage_2.model import load_json
from stage_2.baseline import evaluate as naive
from stage_2.exact import NumberReader
EPS=(0.,1e-8,-1e-8,1e-6,-1e-6,1e-4,-1e-4)
def sha(s): return hashlib.sha256(s.encode()).hexdigest()
def axes(ir):
    rd=NumberReader(); center=np.asarray([float(rd.read(v)) for v in ir.get('center',['0','0'])]);out=[]
    for f in ir['reflections']:
        a=np.array([[float(rd.read(v)) for v in row[:2]] for row in f['matrix'][:2]])
        d=np.eye(2)-a;n=d[:,np.argmax(np.linalg.norm(d,axis=0))];n=n/np.linalg.norm(n);t=np.array([-n[1],n[0]])
        for l in (-2.,-1.,-.5,0.,.5,1.,2.):
            for e in EPS:out.append(center+l*t+e*n)
    return np.asarray(out).reshape(-1,2)
def one(name):
    d=MATRIX/name;r=json.loads((d/'report.json').read_text());source=(d/'original.json').read_text();ir=r['optimized_ast'];shaders=generate(source,r['certificate'],ir)
    pts=np.loadtxt(d/'points.csv',delimiter=',',skiprows=1,usecols=(0,1));extra=axes(ir);q=np.vstack((pts,extra)).astype(np.float32).astype(np.float64)
    if r['certificate'].get('rule_id')=='source_max_prefix_v1':
        ast=parse(source,Policy());ref=np.concatenate([source_naive(ast,q[i:i+1000],scaled=True) for i in range(0,len(q),1000)])
    else:ref=naive(load_json(source),q)[0]
    return dict(id=name,depth=ir['depth'],points=q.tolist(),fp64=ref.tolist(),saved_points=len(pts),axis_points=len(extra),axis_unique_fp32=len(np.unique(q[len(pts):],axis=0)),shaders=shaders,source_hash=r['input_hash'],certificate_hash=r['certificate_hash'],shader_hashes={k:sha(v) for k,v in shaders.items()})
def build(path):
    names=sorted(p.parent.name for p in MATRIX.glob('*/report.json') if json.loads(p.read_text())['status']=='optimized' and p.parent.name not in {'P01','P03','P04_full'});assert len(names)==21
    cases={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        tasks={pool.submit(one,n):n for n in names}
        for f in as_completed(tasks):
            c=f.result();cases[c['id']]=c;print(c['id'],c['saved_points'],c['axis_points'],flush=True)
    data=[cases[n] for n in names];data.sort(key=lambda c:(c['id']=='S3_full_n4',c['id']))
    raw=json.dumps(data,allow_nan=False,separators=(',',':'));bid=sha(raw)
    script=(ROOT/'webgl_probe.js').read_text().strip();assert script.startswith('(() => {') and script.endswith('})();')
    script='function probeOne(DATA) {'+script[len('(() => {'):-len('})();')]+'}'
    script=script.replace("const out=document.getElementById('result');", "const out=document.getElementById('result');let gl=null;").replace("const gl=canvas.getContext", "gl=canvas.getContext").replace("catch(e){out.textContent=JSON.stringify({error:String(e)});}","catch(e){out.textContent=JSON.stringify({error:String(e)});}finally{if(gl){const ext=gl.getExtension('WEBGL_lose_context');if(ext)ext.loseContext();}}")
    html=(ROOT/'matrix_template.html').read_text().replace('__DATA__',raw.replace('</','<\\/')).replace('__ATOL__',str(ATOL)).replace('__BUNDLE_ID__',json.dumps(bid)).replace('__PROBE__',script)
    Path(path).write_text(html,encoding='utf-8');manifest={'scope':'development only, not H or Stage 7','bundle_id':bid,'atol':ATOL,'axis_offsets':EPS,'saved_points':sum(c['saved_points'] for c in data),'axis_points':sum(c['axis_points'] for c in data),'cases':[{k:v for k,v in c.items() if k not in ('points','fp64','shaders')} for c in data]}
    (ROOT/'results'/'expanded_browser_manifest.json').write_text(json.dumps(manifest,indent=2));print(manifest['saved_points'],manifest['axis_points'],bid,flush=True)
if __name__=='__main__':build(sys.argv[1])
