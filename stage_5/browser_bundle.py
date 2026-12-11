"""Standalone browser development probe; no network, no runtime benchmark."""
from pathlib import Path
import json, sys
import numpy as np
from .codegen import generate
from .probe import ROOT,MATRIX,ATOL
from stage_4.source_validator import parse
from stage_4.validator import Policy
from stage_3.source_ast import evaluate as source_naive
from stage_2.model import load_json
from stage_2.baseline import evaluate as naive

def bundle(path, names=('P01','P03','P04_full')):
    cases=[]
    for name in names:
        d=MATRIX/name;r=json.loads((d/'report.json').read_text());source=(d/'original.json').read_text()
        shaders=generate(source,r['certificate'],r['optimized_ast'])
        pts=np.loadtxt(d/'points.csv',delimiter=',',skiprows=1,usecols=(0,1));q=pts.astype(np.float32).astype(np.float64)
        if r['certificate'].get('rule_id')=='source_max_prefix_v1':
            ast=parse(source,Policy());ref=np.concatenate([source_naive(ast,q[i:i+1000],scaled=True) for i in range(0,len(q),1000)])
        else:ref=naive(load_json(source),q)[0]
        cases.append(dict(id=name,points=q.tolist(),fp64=ref.tolist(),shaders=shaders,source_hash=r['input_hash'],certificate_hash=r['certificate_hash']))
    script=(ROOT/'webgl_probe.js').read_text().strip()
    if not script.startswith('(() => {') or not script.endswith('})();'):raise RuntimeError('probe wrapper changed')
    script='function probeOne(DATA) {'+script[len('(() => {'):-len('})();')]+'}'
    data=json.dumps(cases,allow_nan=False).replace('</','<\\/')
    html='''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Fold Synthesis — Stage 5</title><style>body{font:16px system-ui;max-width:880px;margin:40px auto;padding:0 20px;color:#182133}button{padding:10px 18px;font:inherit;margin:8px 8px 8px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef2f6;padding:14px}small{color:#596273}</style><h1>Fold Synthesis — проверка GLSL</h1><p>Три модели, обе версии поля, WebGL 2. Сравнение с FP64 на тех же координатах после округления до FP32. Диагностический допуск 10⁻⁵. Это не бенчмарк GPU.</p><button id="run">Запустить проверку</button><button id="save" disabled>Сохранить JSON</button><pre id="status">Проверка ещё не запущена.</pre><pre id="result" hidden></pre><script>const CASES='''+data+''';const ATOL='''+str(ATOL)+''';\n'''+script+'''
let report=null;const run=document.getElementById('run'),save=document.getElementById('save'),status=document.getElementById('status');
run.onclick=()=>{run.disabled=true;save.disabled=true;status.textContent='Выполняется проверка…';setTimeout(()=>{const rows=[];for(const c of CASES){document.getElementById('result').textContent='';probeOne(c);let raw;try{raw=JSON.parse(document.getElementById('result').textContent)}catch(e){raw={error:String(e)}}const summary={id:c.id,points:c.points.length,metadata:raw.metadata||null,errors:{}};for(const k of ['baseline','folded']){const a=raw.results?.[k];if(!a?.values||a.values.length!==c.fp64.length){summary.errors[k]=a?.error||raw.error||'invalid result length';continue}let max=0,bad=0,sign=0;for(let i=0;i<c.fp64.length;i++){const x=a.values[i],y=c.fp64[i],d=Math.abs(x-y);max=Math.max(max,d);if(d>ATOL)bad++;if((x<0)!==(y<0)&&Math.max(Math.abs(x),Math.abs(y))>ATOL)sign++}summary[k]={max_abs_fp64:max,outside_atol:bad,sign_disagreements:sign,compile_link_ms:a.compile_link_ms}}if(summary.baseline&&summary.folded){let max=0,bad=0;for(let i=0;i<c.fp64.length;i++){const d=Math.abs(raw.results.baseline.values[i]-raw.results.folded.values[i]);max=Math.max(max,d);if(d>ATOL)bad++}summary.pair_max_abs=max;summary.pair_outside_atol=bad}rows.push({summary,raw,source_hash:c.source_hash,certificate_hash:c.certificate_hash});}report={schema:'stage5_development_probe_v1',atol:ATOL,user_agent:navigator.userAgent,results:rows};status.textContent=JSON.stringify(rows.map(r=>r.summary),null,2);save.disabled=false;run.disabled=false;},50)};
save.onclick=()=>{if(!report)return;const u=URL.createObjectURL(new Blob([JSON.stringify(report)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='fold_stage5_webgl_results.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};</script></html>'''
    Path(path).write_text(html)
    print([(c['id'],len(c['points'])) for c in cases]);print(path)
if __name__=='__main__':bundle(sys.argv[1])
