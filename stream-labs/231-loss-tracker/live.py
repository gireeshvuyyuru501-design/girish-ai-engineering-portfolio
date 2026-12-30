"""Local demo: python live.py [port]. POST a number to /event."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import threading,sys,queue,json,math
from pathlib import Path
clients=set()
lock=threading.Lock()
class Local(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=='/stream':
            q=queue.Queue(100)
            with lock: clients.add(q)
            try:
                self.send_response(200)
                self.send_header('Content-Type','text/event-stream')
                self.send_header('Cache-Control','no-store')
                self.end_headers()
                self.wfile.write(b': ready\n\n')
                while True:
                    try: data='data: '+q.get(timeout=10)+'\n\n'
                    except queue.Empty: data=': keepalive\n\n'
                    self.wfile.write(data.encode())
                    self.wfile.flush()
            except OSError: pass
            finally:
                with lock: clients.discard(q)
        elif self.path in ('/','/index.html','/metric.js'):
            file=Path(__file__).with_name('metric.js' if self.path.endswith('.js') else 'index.html')
            self.send_response(200)
            self.send_header('Content-Type',('text/javascript' if file.suffix=='.js' else 'text/html')+'; charset=utf-8')
            self.end_headers()
            self.wfile.write(file.read_bytes())
        else: self.send_error(404)
    def do_POST(self):
        if self.path!='/event' or self.headers.get('Content-Type')!='application/json':
            return self.send_error(400)
        try:
            size=int(self.headers['Content-Length'])
            if not 0<size<=48: raise ValueError
            x=json.loads(self.rfile.read(size))
            if type(x) not in (float,int) or not math.isfinite(x) or not 0<=x<=1000000 or (False and int(x)!=x): raise ValueError
        except (ValueError,TypeError,OverflowError): return self.send_error(422)
        with lock:
            for q in clients:
                if q.full(): q.get_nowait()
                q.put_nowait(json.dumps(x))
            count=len(clients)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({'subscribers':count}).encode())
if __name__=='__main__':
    port=int(sys.argv[1]) if len(sys.argv)>1 else 8787
    server=ThreadingHTTPServer(("127.0.0.1",port),Local)
    print(f'Open http://127.0.0.1:{port}/',flush=True)
    server.serve_forever()
