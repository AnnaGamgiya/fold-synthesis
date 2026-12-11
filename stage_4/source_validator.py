"""Independent, restricted source max-field certificate checker."""
import json,tempfile
from pathlib import Path
import sympy as sp
from stage_2.model import clean
from stage_2.exact import eq,sign,InputError,BudgetError,NumberReader
from stage_3.source_ast import load,Combine,Disk,HalfPlane
from .validator import Policy,Result,digest,strict_json,require,fields,key,seq

def parse(source,policy):
    obj=strict_json(source,policy.byte_cap)
    fields(obj,'schema op depth seed layer_zero maps output_scale'.split())
    require(obj['schema']=='stage3_source_v1' and obj['op']=='prefix_recursive_min','source schema')
    seq(obj['maps'],cap=32)
    # The Stage 3 parser is a local fixture reader. Validate its wire grammar
    # before invoking it; the rule does not silently ignore unknown fields.
    count=0
    def check(e,depth=0):
        nonlocal count
        count+=1
        if count>256 or depth>32: raise BudgetError('source AST size')
        require(type(e) is dict,'expression')
        op=e.get('op')
        if op=='halfplane':
            fields(e,['op','normal','offset']);seq(e['normal'],2)
        elif op=='circle':
            fields(e,['op','center','radius']);seq(e['center'],2)
        elif op in ('min','max'):
            fields(e,['op','children']);require(bool(seq(e['children'],cap=128)),'empty combine')
            for child in e['children']:check(child,depth+1)
        elif op=='orthogonal_pullback':
            fields(e,['op','matrix','child']);seq(e['matrix'],2)
            for row in e['matrix']:seq(row,2)
            check(e['child'],depth+1)
        else:raise InputError('unsupported source expression')
    check(obj['seed']);check(obj['layer_zero'])
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'source.json';p.write_text(json.dumps(obj));return load(p)

def validate_source(source,certificate,policy=Policy(),runtime_work_cap=None):
    work=0; cap=policy.work_cap if runtime_work_cap is None else min(policy.work_cap,runtime_work_cap)
    def tick(n=1):
        nonlocal work
        if work+n>cap:raise BudgetError('work')
        work+=n
    try:
        tick()
        ast=parse(source,policy); w=strict_json(certificate,policy.byte_cap)
        fields(w,'rule_id source_hash policy_hash reference group folds'.split())
        require(w['rule_id']=='source_max_prefix_v1' and w['source_hash']==digest(json.loads(source)) and w['policy_hash']==policy.digest(),'binding')
        require(type(w['reference']) is int and 0<=w['reference']<len(ast.maps),'reference')
        require(0<ast.depth<=64 and len(ast.maps)==6 and len({t.id for t in ast.maps})==6,'maps/depth')
        reader=NumberReader(); I=sp.eye(2)
        def mat(x):
            require(type(x) is list and len(x)==2 and all(type(r) is list and len(r)==2 for r in x),'matrix')
            return clean(sp.Matrix([[reader.read(v) for v in r] for r in x]))
        require(type(w['group']) is list and len(w['group'])==6<=policy.group_cap,'group size')
        G=[mat(x) for x in w['group']]; K={key(g) for g in G}
        require(len(K)==6 and key(I) in K,'group identity')
        for g in G:
            require(key(g.T*g)==key(I),'isometry')
            for h in G:tick();require(key(clean(g*h)) in K,'closure')
        axes=[g for g in G if eq(g.det(),-1)]
        require(len(axes)==3,'reflection count')
        def normal(g):
            A=I-g; return clean(next(A[:,i] for i in range(2) if any(sign(v)!=0 for v in A[:,i])))
        ns=[normal(g) for g in axes]
        require(len({key(g) for g in axes})==3,'axes')
        def sig(p):return tuple(sign(n.dot(p)) for n in ns)
        v=next((sp.Matrix([1,t]) for t in range(4) if 0 not in sig(sp.Matrix([1,t]))),None)
        require(v is not None,'representative')
        reps=[clean(g*v) for g in G];require(len({sig(p) for p in reps})==6,'chamber coverage')
        leaf=ast.layer_zero;require(isinstance(leaf,Combine) and leaf.op=='max','leaf')
        disks=[e for e in leaf.children if isinstance(e,Disk)]; planes=[e for e in leaf.children if isinstance(e,HalfPlane)]
        require(len(disks)==1 and len(planes)==3 and len(leaf.children)==4,'leaf terms')
        d=disks[0];r=d.radius;require(all(eq(x,0) for x in d.center) and all(eq(e.offset,r/2) for e in planes),'leaf parameters')
        N=[sp.Matrix(e.normal) for e in planes];require(len({key(n) for n in N})==3,'normals')
        ref=ast.maps[w['reference']];s=ref.scale;c=ref.translation
        require(sign(s)>0 and sign(1-s)>0,'scale')
        centers={key(t.translation):t for t in ast.maps};require(len(centers)==6,'centers')
        for g in G:
            tick();require(key(clean(g*c)) in centers,'orbit')
            t=centers[key(clean(g*c))]
            require(eq(t.scale,s) and key(t.orthogonal) in K,'map scale/orientation')
            require({key(clean(t.orthogonal*n)) for n in N}=={key(clean(g*ref.orthogonal*n)) for n in N},'first layer orientation')
            require(sign((r*(1-s))**2-t.translation.dot(t.translation))>=0,'unit disk invariant')
        target=sig(c);require(0 not in target,'reference chamber')
        require(type(w['folds']) is list and 0<len(w['folds'])<=policy.path_cap,'folds')
        folds=[]
        for f in w['folds']:
            fields(f,['matrix','side']);g=mat(f['matrix']);require(key(g) in {key(a) for a in axes},'fold axis')
            n=normal(g);side=f['side'];require(type(side) is int and side in (-1,1) and sign(n.dot(c))==side,'side')
            n=-side*n; a=-n.dot(c); require(sign(a)>=0 and sign(a*a-(s*r)**2*n.dot(n))>=0,'reference disk outside chamber')
            for h in G:
                for m in N:
                    tick();z=clean(h*m).dot(n)
                    require(sign(z)>=0 or sign(4*z*z-n.dot(n))>=0,'lemma normal')
            folds.append((g,n))
        for p in reps:
            for g,n in folds:
                tick()
                if sign(n.dot(p))>0:p=clean(g*p)
            require(sig(p)==target,'fold coverage')
        return Result(True,'OK',work,digest(w))
    except BudgetError:return Result(False,'SEARCH_BUDGET_EXCEEDED',work)
    except Exception as e:return Result(False,'CERTIFICATE_INVALID: '+str(e),work)
