"""python -m stage_2.cli MODEL.json POINTS.json [--geometry]"""
import argparse,json,sys
from .model import load_file
from .baseline import evaluate
from .geometry import boundary
from .exact import InputError,BudgetError

def main():
    a=argparse.ArgumentParser(description=__doc__); a.add_argument('model'); a.add_argument('points'); a.add_argument('--geometry',action='store_true'); args=a.parse_args()
    try:
        m=load_file(args.model)
        with open(args.points,encoding='utf-8') as f: p=json.load(f)
        v,c=evaluate(m,p)
        result={'source_hash':m.digest(),'depth':m.depth,'raw_maps':m.raw_map_count,'unique_maps':len(m.maps),'raw_base':m.raw_base_count,'unique_base':len(m.base),'field':v.tolist(),'counters':c.json()}
        if args.geometry:
            b=boundary(m); result['geometry_sdf']=b.sdf(p).tolist(); result['geometry_pieces']=len(b.pieces); result['geometry_epsilon']=b.epsilon
        print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
    except (InputError,BudgetError) as e:
        print(json.dumps({'status':'error','reason':str(e)},ensure_ascii=False),file=sys.stderr); return 2
    return 0
if __name__=='__main__': raise SystemExit(main())
