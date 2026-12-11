"""Recalculate all browser comparisons against the frozen HTML reference.
Does not rerun WebGL or independently recompute the FP64 field from AST.
"""
import hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent
MATRIX=ROOT.parent/'stage_4/results/anchor_filter/final_matrix'
ATOL=1e-5

def sha(s): return hashlib.sha256(s).hexdigest()
def load(p): return json.loads(p.read_text())
def metrics(a,b):
    e=np.abs(a-b)
    return dict(max_abs_fp64=float(e.max()),mean_abs=float(e.mean()),outside_atol=int(np.sum(e>ATOL)),sign_disagreements=int(np.sum(((a<0)!=(b<0))&(np.maximum(np.abs(a),np.abs(b))>ATOL))),raw_sign_disagreements=int(np.sum((a<0)!=(b<0))))
def compare(recalc,reported):
    for k in ('max_abs_fp64','mean_abs','outside_atol','sign_disagreements'):
        if k in reported: assert np.isclose(recalc[k],reported[k],rtol=1e-12,atol=1e-20),(k,recalc,reported)
def audit(html,result,expanded):
    text=html.read_text(); start=text.index('const CASES=')+len('const CASES=');cases,end=json.JSONDecoder().raw_decode(text[start:]); report=load(result)
    assert report['atol']==ATOL
    assert len(cases)==len(report['results'])
    if expanded:
        manifest=load(ROOT/'results/expanded_browser_manifest.json');assert report['complete'] is True
        assert report['bundle_id']==manifest['bundle_id']==sha(text[start:start+end].replace('<\\/','</').encode())
        assert report['expected_cases']==[c['id'] for c in cases]
    rows=[]
    for c,r in zip(cases,report['results']):
        s=r['summary']; name=c['id']; assert s['id']==name and not s['errors'];assert s['points']==len(c['points'])==len(c['fp64'])
        assert c['source_hash']==r['source_hash'] and c['certificate_hash']==r['certificate_hash']
        frozen=load(MATRIX/name/'report.json'); assert c['source_hash']==frozen['input_hash'] and c['certificate_hash']==frozen['certificate_hash']
        hashes={k:sha(v.encode()) for k,v in c['shaders'].items()}
        if expanded: assert hashes==c['shader_hashes']==r['shader_hashes']
        else:
            for k,v in c['shaders'].items(): assert v==(ROOT/'results'/name/(k+'.glsl')).read_text()
        p=np.asarray(c['points']); ref=np.asarray(c['fp64']); assert np.array_equal(p,p.astype(np.float32).astype(np.float64)) and np.isfinite(ref).all()
        assert r['raw']['metadata']==s['metadata'] and s['metadata']['highp']==dict(precision=23,rangeMin=127,rangeMax=127)
        n=len(ref); saved=c.get('saved_points',n); axis=n-saved
        if expanded:
            assert axis==c['axis_points']==s['axis_points']; assert saved==s['saved_points']; assert len(np.unique(p[saved:],axis=0))==c['axis_unique_fp32']==s['axis_unique_fp32']
        row=dict(id=name,points=n,saved_points=saved,axis_points=axis,axis_unique_fp32=c.get('axis_unique_fp32',0),coordinate_min=p.min(axis=0).tolist(),coordinate_max=p.max(axis=0).tolist(),reference_max_abs=float(np.abs(ref).max()),source_hash=c['source_hash'],certificate_hash=c['certificate_hash'],shader_hashes=hashes,shader_bytes={k:len(v.encode()) for k,v in c['shaders'].items()},metadata=s['metadata'])
        vals={}
        for k in ('baseline','folded'):
            raw=r['raw']['results'][k];a=np.asarray(raw['values']);assert a.shape==(n,) and np.isfinite(a).all() and np.array_equal(a,a.astype(np.float32).astype(np.float64));vals[k]=a
            m=metrics(a,ref);compare(m,s[k]); assert raw['compile_link_ms']==s[k]['compile_link_ms']; m['compile_link_ms']=raw['compile_link_ms']
            if axis:
                for label,sl in [('axes',slice(saved,None)),('saved',slice(0,saved))]:
                    m[label]=metrics(a[sl],ref[sl]);compare(m[label],s[k][label])
            row[k]=m
        pair=metrics(vals['baseline'],vals['folded']);compare(pair,{'max_abs_fp64':s['pair_max_abs'],'outside_atol':s['pair_outside_atol'],**({'mean_abs':s['pair_mean_abs'],'sign_disagreements':s['pair_sign_disagreements']} if expanded else {})});row['pair']=pair
        rows.append(row)
    return dict(html_sha256=sha(html.read_bytes()),result_sha256=sha(result.read_bytes()),rows=rows)

def main():
    a=audit(ROOT/'results/Fold_Stage5_WebGL_check.html',ROOT/'results/fold_stage5_webgl_results.json',False)
    b=audit(ROOT/'results/Fold_Stage5_WebGL_matrix.html',Path(sys.argv[1]),True)
    rows=a['rows']+b['rows']; assert len(set(r['id'] for r in rows))==24
    total=dict(configurations=len(rows),points=sum(r['points'] for r in rows),saved_points=sum(r['saved_points'] for r in rows),axis_points=sum(r['axis_points'] for r in rows),axis_unique_fp32_per_case_sum=sum(r['axis_unique_fp32'] for r in rows))
    total['shader_outputs']=2*total['points'];total['coordinate_min']=np.min([r['coordinate_min'] for r in rows],axis=0).tolist();total['coordinate_max']=np.max([r['coordinate_max'] for r in rows],axis=0).tolist()
    for k in ('baseline','folded','pair'):
        total[k]={field:sum(r[k][field] for r in rows) for field in ('outside_atol','sign_disagreements','raw_sign_disagreements')};total[k]['max_abs']=max(r[k]['max_abs_fp64'] for r in rows);total[k]['worst_case']=max(rows,key=lambda r:r[k]['max_abs_fp64'])['id'];total[k]['mean_abs']=sum(r['points']*r[k]['mean_abs'] for r in rows)/total['points']
        if k!='pair':total[k]['axis_max_abs']=max(r[k]['axes']['max_abs_fp64'] for r in rows if r['axis_points'])
    out=dict(schema='stage5_full_development_audit_v1',atol=ATOL,initial=a,expanded=b,total=total,limitations=['Frozen HTML FP64 reference; not fresh AST recomputation','Browser metadata not proof of physical GPU identity','Development only; no H; no runtime benchmark','Axis additions for 21 cases only'])
    (ROOT/'results/full_browser_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(total,indent=2))
if __name__=='__main__':main()
