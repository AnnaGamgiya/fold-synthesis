"""Stage 4 development matrix; not the preregistered Stage 7 experiment or hidden H."""
import copy,json
from pathlib import Path
from stage_2.fixtures import model,circle,triangle,union,mapping,cases
from stage_3.source_ast import FIXTURE

S3={'sqrt':3}; S2={'sqrt':2}; S5={'sqrt':5}
def neg(x):return {'neg':x}
def mul(a,b):return {'mul':[a,b]}
def add(a,b):return {'add':[a,b]}
def div(a,b):return {'div':[a,b]}
def clone(x):return copy.deepcopy(x)
def at(points,s='1/3',base=None,n=2):
    return model(circle((0,0),'1/10') if base is None else base,[mapping(str(i),s,p) for i,p in enumerate(points)],n)
def regular(k,R):
    if k==4:u=[(1,0),(0,1),(-1,0),(0,-1)]
    elif k==5:
        a=div(add(S5,-1),4); b=div({'sqrt':add(10,mul(2,S5))},4)
        c=neg(div(add(S5,1),4));d=div({'sqrt':add(10,neg(mul(2,S5)))},4)
        u=[(1,0),(a,b),(c,d),(c,neg(d)),(a,neg(b))]
    elif k==6:
        h=div(S3,2);u=[(1,0),('1/2',h),('-1/2',h),(-1,0),('-1/2',neg(h)),('1/2',neg(h))]
    elif k==8:
        h=div(S2,2);u=[(1,0),(h,h),(0,1),(neg(h),h),(-1,0),(neg(h),neg(h)),(0,-1),(h,neg(h))]
    else:raise ValueError(k)
    return [(mul(R,x),mul(R,y)) for x,y in u]

def all_cases():
    root=Path(__file__).parent.parent
    previous=cases(); out=[]
    def add_case(id,obj,expect='safe',origin='Stage 4 proposed fixture',corpus='development',**kwargs):
        out.append(dict(id=id,source=json.dumps(obj,sort_keys=True,ensure_ascii=False),expect=expect,origin=origin,corpus=corpus,**kwargs))
    # All original 20 Stage 2 calibration configurations, unchanged source JSON and coordinates.
    for path in sorted((root/'stage_2/examples').glob('*_n*.json')):
        name,depth=path.stem.rsplit('_n',1); obj=json.loads(path.read_text()); n=int(depth)
        expect='unchanged' if n==0 or name=='unequal_scale' else 'optimized'
        add_case('S2_'+path.stem,obj,expect,'Stage 2 calibration','stage2',case=name,depth=n)
    full=json.loads(FIXTURE.read_text())
    for n in range(5):add_case('S3_full_n'+str(n),dict(full,depth=n),'unchanged' if n==0 else 'optimized','Stage 3 local source AST','stage3',depth=n)
    p01=at([('-1/2',0),('1/2',0)],n=3)
    p02=at([('1/2','1/2'),('-1/2','1/2'),('-1/2','-1/2'),('1/2','-1/2')],'1/4',n=2)
    add_case('P01',p01,'optimized','Stage 1 P01 maps, development depth 3')
    add_case('P02',p02,'optimized','Stage 1 P02 maps, development depth 2')
    add_case('P03',previous['serpinski'],'optimized','Stage 2 exact fixture')
    add_case('P04_pure',previous['hexify'],'optimized','Stage 2 exact fixture')
    add_case('P04_full',full,'optimized','Stage 3 exact local AST')
    add_case('P05',at(regular(5,'1/2'),'1/5',n=2))
    add_case('P06',at(regular(6,'1/2'),'1/5',n=2))
    add_case('P07',at(regular(8,'1/2'),'1/5',n=2))
    add_case('P08',at(regular(4,'1/4'),'1/2',circle(),2))
    # New development examples: displaced reflection and non-axis-aligned reflection with map orientations.
    add_case('P09',at([('-1/3',0),('5/3',0)],'1/3',circle((1,0),'1/10'),3),'optimized')
    r=[['7/25','-24/25'],['-24/25','-7/25']]
    p10=model(circle((0,0),'1/10'),[mapping('a','1/3',('3/10','2/5')),mapping('b','1/3',('-3/10','-2/5'),r)],3)
    add_case('P10',p10,'optimized')
    add_case('N01',at([(0,0),(1,0),('1/5','3/7')]),'unchanged')
    n02=clone(p02);n02['transforms'][0]['translation'][0]='500001/1000000';add_case('N02',n02,'safe')
    n03=clone(p10);n03['transforms'][1]['orthogonal']=[[0,-1],[1,0]];add_case('N03',n03,'safe')
    add_case('N04',previous['unequal_scale'],'unchanged','Stage 2 unequal scales')
    n05=clone(p01);n05['transforms'][0]['orthogonal']=[[2,0],[0,1]];add_case('N05',n05,'unchanged')
    add_case('N06',at([('-1/4',0),('1/4',0)],'1/2',circle(),2),'safe')
    add_case('N07',at([('-1/2',0),('1/2',0)],'1/2',circle(),2),'optimized')
    n08=clone(p01);n08['base']=dict(type='intersection',children=[circle(),circle()]);add_case('N08',n08,'unchanged')
    hexmaps=previous['hexify']['transforms'];h=div(S3,2)
    aligned=union(*[circle(v,'13/100') for v in [('2/5',0),('-1/5',mul('2/5',h)),('-1/5',neg(mul('2/5',h)))]])
    rotated=union(*[circle(v,'13/100') for v in [(0,'2/5'),(neg(mul('2/5',h)),'-1/5'),(mul('2/5',h),'-1/5')]])
    add_case('O01',model(aligned,hexmaps,1),'safe','Stage 1 / Stage 0.5 exact control')
    add_case('O02',model(rotated,hexmaps,1),'safe','Stage 1 / Stage 0.5 exact rotated control')
    add_case('O03',model(union(circle((1,0),'1/4'),circle((-3,0),'1/4')),[mapping('a'),mapping('b',1,(0,0),((-1,0),(0,1)))],1),'unchanged','Stage 1 counterexample')
    outside=union(*[circle(v,'2/5') for v in [(0,1),(neg(h),'-1/2'),(h,'-1/2')]])
    add_case('O04',model(outside,hexmaps,1),'safe','Stage 0 reviewer outside-disk control')
    star=union(triangle(((1,0),('-1/2',h),('-1/2',neg(h)))),triangle(((-1,0),('1/2',neg(h)),('1/2',h))))
    add_case('O05',model(star,hexmaps,1),'safe','Stage 0.5 star of exact triangle fields')
    add_case('O06',model(circle(('35/100','1/10'),'13/100'),hexmaps,1),'safe','Stage 1 asymmetric control')
    add_case('O07',at([(-1,0),(0,0),(1,0)],1,n=2),'safe')
    add_case('O08',at([('-1/5',0),('1/5',0)],'1/2',circle(),2),'unchanged')
    dup=clone(p01);dup['transforms'].append(dict(dup['transforms'][0],id='duplicate'));add_case('O09',dup,'optimized')
    return out
