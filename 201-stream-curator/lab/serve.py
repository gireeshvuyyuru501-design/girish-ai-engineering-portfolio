"""Serve a trained ONNX artifact locally."""
from http.server import BaseHTTPRequestHandler,HTTPServer
import json
from lab.guard import validate
import numpy as np
import onnxruntime as ort


def generate(session,prompt):
    seq = list(prompt.encode()[:76])+[257]
    output = []
    for _ in range(48):
        ids = np.array([seq+[256]*(128-len(seq))],dtype=np.int32)
        token = int(session.run(None,{"ids":ids})[0].argmax())
        if token >= 256:
            break
        seq.append(token)
        output.append(token)
    return bytes(output).decode(errors="replace")


class API(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/generate":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length",0))
            if not 0 < size <= 4096:
                raise ValueError()
            request = json.loads(self.rfile.read(size))
            prompt = request.get("instruction") if isinstance(request,dict) else None
            if not isinstance(prompt,str) or not prompt.strip() or len(prompt.encode())>76:
                raise ValueError()
        except ValueError:
            return self.send_error(400)
        raw = generate(self.server.model,prompt)
        data = json.dumps({"completion":raw,"demo":True,**validate(prompt,raw)}).encode()
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__=="__main__":
    with HTTPServer(("127.0.0.1",8791),API) as server:
        server.model = ort.InferenceSession("run/repository/curator/1/model.onnx",providers=["CPUExecutionProvider"])
        server.serve_forever()
