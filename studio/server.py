"""Loopback-only local HTTP frontend. All numerical jobs execute in subprocesses."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse,json,os,sys,subprocess,threading
ROOT=Path(__file__).resolve().parents[1]; HERE=Path(__file__).resolve().parent
PRESETS={'circle':'stage_6/results/R_execution/R01/original.json','triangle':'stage_4/results/anchor_filter/final_matrix/S2_serpinski_n3/original.json','square':'stage_6/results/R_execution/R04/original.json','oblique':'stage_6/results/R_execution/R02/original.json','reject':'stage_6/results/R_execution/R12/original.json','snow':'stage_4/results/anchor_filter/final_matrix/S3_full_n3/original.json'}
LOCK=threading.Lock()
def presets():
    p={k:json.loads((ROOT/v).read_text()) for k,v in PRESETS.items()}
    # The original Sierpinski example points right. Rotate source geometry and translations
    # by +90 degrees, in exact arithmetic, not just the drawing.
    def neg(v):
        if type(v) is int:return -v
        if isinstance(v,dict) and set(v)=={'neg'}:return v['neg']
        return {'neg':v}
    def rotate(v):return [neg(v[1]),v[0]]
    t=p['triangle'];t['base']['vertices']=[rotate(v) for v in t['base']['vertices']]
    for m in t['transforms']:
        assert m['orthogonal']==[[1,0],[0,1]]
        m['translation']=rotate(m['translation'])
    p['circle']['depth']=2;p['circle']['base']['radius']='4/5'
    return p
class Handler(BaseHTTPRequestHandler):
    def send(self,data,typ='application/json; charset=utf-8',status=200):
        if not isinstance(data,bytes):data=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status);self.send_header('Content-Type',typ);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(data)
    def do_GET(self):
        if self.path=='/':return self.send((HERE/'index.html').read_bytes(),'text/html; charset=utf-8')
        if self.path=='/app.js':return self.send((HERE/'app.js').read_bytes(),'text/javascript; charset=utf-8')
        if self.path=='/presets':return self.send(presets())
        self.send({'error':'Not found'},status=404)
    def do_POST(self):
        if self.path!='/run':return self.send({'error':'Not found'},status=404)
        origin=self.headers.get('Origin');host=self.headers.get('Host','');port=self.server.server_port
        if host not in (f'127.0.0.1:{port}',f'localhost:{port}') or (origin and origin not in (f'http://127.0.0.1:{port}',f'http://localhost:{port}')):return self.send({'error':'Origin rejected'},status=403)
        if self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.send({'error':'JSON required'},status=415)
        try:
            size=int(self.headers.get('Content-Length','0'));assert 0<size<=2_100_000
            req=json.loads(self.rfile.read(size));assert req['action'] in ('preview','compile','render') and isinstance(req['source'],str) and len(req['source'].encode())<=1_000_000
        except Exception:return self.send({'error':'Некорректный запрос'},status=400)
        if not LOCK.acquire(False):return self.send({'error':'Уже выполняется операция'},status=409)
        try:
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            p=subprocess.run([sys.executable,'-m','studio.worker'],cwd=ROOT,input=json.dumps(req),text=True,capture_output=True,timeout=100,env=env)
            if p.returncode:return self.send({'error':'Worker failed','diagnostic':p.stderr[-2000:]},status=500)
            return self.send(json.loads(p.stdout))
        except subprocess.TimeoutExpired:return self.send({'error':'Превышен лимит времени операции'},status=504)
        except Exception as e:return self.send({'error':str(e)},status=500)
        finally:LOCK.release()

def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8765);a=p.parse_args();print(f'Fold Synthesis Studio: http://127.0.0.1:{a.port}/',flush=True);ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
if __name__=='__main__':main()
