"""Local, single-writer instruction curation service."""
import argparse
import json
import os
import sqlite3
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer


def normalize(row):
    if not isinstance(row, dict):
        raise ValueError("object required")
    prompt, answer, quality = (row.get(k) for k in ("instruction", "output", "quality"))
    if not all(isinstance(x, str) and x.strip() and len(x) <= 4000 for x in (prompt, answer)):
        raise ValueError("instruction and output require 1–4000 characters")
    if type(quality) not in (int, float) or not 0 <= quality <= 1:
        raise ValueError("quality must be between 0 and 1")
    return (" ".join(prompt.casefold().split()), prompt.strip(), answer.strip(), quality)


def project(x, k, gpu):
    dims = min(12, x.shape[0]-1, x.shape[1])
    if gpu:
        import cupy as cp
        import torch
        from cuml.decomposition import PCA
        from cuml.cluster import KMeans
        z = PCA(n_components=dims, output_type="cupy").fit_transform(cp.asarray(x))
        z = cp.ascontiguousarray(z)
        # Share just the reduced matrix with PyTorch, checking aliasing at runtime.
        tensor = torch.from_dlpack(z)
        if tensor.data_ptr() != z.data.ptr:
            raise RuntimeError("DLPack copy detected")
        norm = float(tensor.norm(dim=1).mean().item())
        labels = KMeans(n_clusters=k, random_state=42, n_init=5,
                        output_type="cupy").fit_predict(z)
        cp.cuda.runtime.deviceSynchronize()
        return labels.get().tolist(), norm
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    z = PCA(n_components=dims, random_state=42).fit_transform(x)
    labels = KMeans(n_clusters=k, random_state=42, n_init=5).fit_predict(z)
    return labels.tolist(), float(np.linalg.norm(z, axis=1).mean())


class Curator:
    def __init__(self, path=":memory:", gpu=False, budget=12, check_thread=True):
        if budget < 1:
            raise ValueError("positive budget required")
        self.db = sqlite3.connect(path, check_same_thread=check_thread)
        self.gpu, self.budget = gpu, budget
        self.db.execute("CREATE TABLE IF NOT EXISTS samples(key TEXT PRIMARY KEY, prompt TEXT, answer TEXT, quality REAL)")

    def ingest(self, batch):
        if not isinstance(batch, list) or not 1 <= len(batch) <= 512:
            raise ValueError("expected an array of 1–512 records")
        start = time.perf_counter()
        rows = [normalize(r) for r in batch]
        if self.gpu:
            import cudf
            cols = ["key", "prompt", "answer", "quality"]
            frame = cudf.DataFrame(dict(zip(cols, map(list, zip(*rows)))))
            frame["seq"] = list(range(len(rows)))
            frame = frame.sort_values(["quality","seq"], ascending=[False,True])
            rows = list(frame.drop_duplicates(subset=["key"])[cols].to_pandas().itertuples(index=False, name=None))
        before = self.db.execute("SELECT count(*) FROM samples").fetchone()[0]
        with self.db:
            self.db.executemany("""INSERT INTO samples VALUES(?,?,?,?)
                ON CONFLICT(key) DO UPDATE SET prompt=excluded.prompt,
                answer=excluded.answer,quality=excluded.quality
                WHERE excluded.quality > samples.quality""", rows)
            result = self.snapshot()
        result.update(received=len(batch), duplicates=len(batch)-result["unique"]+before,
                      elapsed_ms=round((time.perf_counter()-start)*1000, 2))
        return result

    def snapshot(self):
        raw = self.db.execute("SELECT prompt,answer,quality FROM samples ORDER BY rowid DESC LIMIT 2048").fetchall()
        total = self.db.execute("SELECT count(*) FROM samples").fetchone()[0]
        k = min(6, self.budget, len(raw))
        labels, norm = [0]*len(raw), None
        if k > 1:
            x = HashingVectorizer(n_features=512, analyzer="char_wb", ngram_range=(3,5),
                                  dtype=np.float32).transform(r[0] for r in raw).toarray()
            labels, norm = project(x, k, self.gpu)
        groups = {}
        for label, (p,a,q) in zip(labels, raw):
            groups.setdefault(label, []).append(dict(instruction=p, output=a, quality=q))
        for group in groups.values():
            group.sort(key=lambda r: (-r["quality"],r["instruction"]))
        ranked = sorted((rank,-r["quality"],r["instruction"],label,r)
                        for label,g in groups.items() for rank,r in enumerate(g))
        selected = [dict(r, cluster=label) for _,_,_,label,r in ranked[:self.budget]]
        return dict(backend="rapids" if self.gpu else "cpu", unique=total, window=len(raw),
                    clusters=len(groups), mean_norm=norm, selected=selected)


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, status=200, mime="application/json"):
        buf = data if isinstance(data,bytes) else json.dumps(data,allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Content-Length",str(len(buf)))
        self.end_headers()
        self.wfile.write(buf)

    def do_GET(self):
        if self.path == "/":
            return self.reply(Path(__file__).with_name("index.html").read_bytes(),mime="text/html")
        if self.path not in ("/snapshot","/sft"):
            return self.send_error(404)
        snap = self.server.lab.snapshot()
        if self.path == "/snapshot":
            return self.reply(snap)
        self.reply(b"".join((json.dumps({k:r[k] for k in ("instruction","output")})+"\n").encode()
                            for r in snap["selected"]),mime="application/x-ndjson")

    def do_POST(self):
        if self.path != "/batch":
            return self.send_error(404)
        try:
            n = int(self.headers.get("Content-Length","0"))
            if not 0 < n <= 2000000:
                return self.send_error(413)
            self.reply(self.server.lab.ingest(json.loads(self.rfile.read(n))))
        except ValueError as e:
            self.reply({"error":str(e)},400)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu",action="store_true")
    p.add_argument("--db",default="stream.db")
    p.add_argument("--port",default=8787,type=int)
    args = p.parse_args()
    server = HTTPServer(("127.0.0.1",args.port),Handler)
    server.lab = Curator(args.db,args.gpu)
    if args.gpu:
        project(np.eye(8,dtype=np.float32),3,True)
    server.serve_forever()
