"""Independent Stage 2 calibration fixtures; not the final P/N matrix."""
import copy

def mapping(id='a',s=1,b=(0,0),O=((1,0),(0,1)),direction='forward'):
    return {'id':id,'direction':direction,'scale':s,'orthogonal':[list(r) for r in O],'translation':list(b)}
def circle(c=(0,0),r=1): return {'type':'circle','center':list(c),'radius':r}
def triangle(v=((0,0),(2,0),(0,2))): return {'type':'triangle','vertices':[list(x) for x in v]}
def square(x0=0,y0=0): return {'type':'regular_polygon','vertices':[[x0,y0],[x0+1,y0],[x0+1,y0+1],[x0,y0+1]]}
def union(*children): return {'type':'union','children':list(children)}
def model(base=None,maps=None,n=0):
    return {'schema_version':1,'operation':'recursive_min','depth':n,'base':base if base is not None else circle(),'transforms':maps if maps is not None else [mapping()]}
def cases():
    r3={'sqrt':3}; halfsqrt={'div':[r3,2]}; neg={'neg':halfsqrt}
    # Known independent examples: direct maps, not prescriptions for synthesis.
    tri=triangle(((1,0),('-1/2',halfsqrt),('-1/2',neg)))
    serp=[mapping('a','1/2',('1/2',0)),mapping('b','1/2',('-1/4',{'div':[r3,4]})),mapping('c','1/2',('-1/4',{'neg':{'div':[r3,4]}}))]
    # Six forward maps obtained by explicitly inverting the original six Keeter coordinate maps.
    # q = (3px + dx, sign*3py + dy) => p = (qx-dx, sign*(qy-dy))/3.
    hexmaps=[]
    for i,(sg,dx,dy) in enumerate([(-1,0,2),(1,0,2),(-1,r3,-1),(-1,{'neg':r3},-1),(1,{'neg':r3},-1),(1,r3,-1)]):
        hexmaps.append(mapping(str(i),'1/3',({'div':[{'neg':dx},3]},f'{-sg*dy}/3'),((1,0),(0,sg))))
    return {
        'circle':model(), 'triangle':model(triangle()), 'square':model(square()),
        'overlapping_disks':model(union(circle(('-1/2',0)),circle(('1/2',0)))),
        'shared_edge':model(union(square(),square(1,0))),
        'touching_disks':model(union(circle((-1,0)),circle((1,0)))),
        'nested_disks':model(union(circle(),circle((0,0),'1/2'))),
        'mixed':model(union(square(),circle((1,'1/2'),'1/2'))),
        'unequal_scale':model(circle((0,0),'1/10'),[mapping('a','1/2',(-1,0)),mapping('b','1/3',(1,0))],2),
        'serpinski':model(tri,serp,3),
        'hexify':model(circle((0,0),'1/2'),hexmaps,3),
    }
