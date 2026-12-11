"""Component cost calibration only: fixed path lengths, no synthesis or runtime speedup."""
from dataclasses import asdict
import json, platform
from stage_2.fixtures import cases, model, mapping, circle
from stage_2.model import load_json
from .cost import estimate, Weights

def run():
    fixtures=cases()
    fixtures['mirror']=model(circle(),[mapping('a','1/2',('1/2',0)),mapping('b','1/2',('-1/2',0))])
    rows=[]
    for name,l in [('mirror',1),('serpinski',3),('hexify',3)]:
        for n in range(11):
            raw=dict(fixtures[name],depth=n)
            ast=load_json(json.dumps(raw)); e=estimate(ast,l)
            rows.append(dict(fixture=name,**asdict(e),profitable=e.profitable))
    return {'scope':'component proxy, fixed path lengths; no runtime measurement or synthesis','python':platform.python_version(),'weights':asdict(Weights()),'rows':rows}

if __name__=='__main__': print(json.dumps(run(),indent=2))
