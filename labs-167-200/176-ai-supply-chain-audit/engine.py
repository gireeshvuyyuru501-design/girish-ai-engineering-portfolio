import math, random, statistics, hashlib, json, sqlite3, tempfile, pathlib, collections, time, heapq, re, itertools, hmac
from statistics import mean, median

def result(metrics, chart, points, columns, rows, note):
    return dict(metrics=metrics, chart=chart, points=points, columns=columns, rows=rows, note=note)
def pct(x): return f'{100*x:.1f}%'
def f(x): return f'{x:.3f}'
def mae(a,b): return mean(abs(x-y) for x,y in zip(a,b))
def accuracy(a,b): return mean(x==y for x,y in zip(a,b))
def sigmoid(x): return 1/(1+math.exp(-max(-30,min(30,x))))
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def percentile(a,q): return sorted(a)[min(len(a)-1,max(0,math.ceil(q*len(a))-1))]

def run(s):
    artifacts={'model.json':b'{"model":"synthetic","version":1}','config.json':b'{"threshold":0.7}','README.md':b'Demo artifact notes'};expected={k:hashlib.sha256(v).hexdigest() for k,v in artifacts.items()};secret=b'local-demo-key-not-a-credential';signatures={k:hmac.new(secret,v,hashlib.sha256).hexdigest() for k,v in artifacts.items()};modified=dict(artifacts)
    if s>=2:modified['model.json']+=b'changed'
    if s>=3:modified['config.json']+=b'changed'
    rows=[];points=[];verified=0
    for k,v in modified.items():
        sha=hashlib.sha256(v).hexdigest();ok=sha==expected[k] and hmac.compare_digest(signatures[k],hmac.new(secret,v,hashlib.sha256).hexdigest());verified+=ok;rows.append((k,len(v),expected[k][:12],sha[:12],'Verified' if ok else 'Mismatch'));points.append((k,1,int(ok)))
    assert verified==4-s
    return result([('Artifacts','3','Synthetic inventory'),('Verified',str(verified),'SHA-256 + demo HMAC'),('Tampered',str(3-verified),'Controlled scenario'),('Signing','Local demo key','Not a trust chain')],('Integrity checks','Expected','Verified'),points,['Artifact','Bytes','Expected hash prefix','Actual hash prefix','Result'],rows,'Local file inventory and integrity check; hardcoded demonstration HMAC key is not secure provenance. No CycloneDX-compliant SBOM or Sigstore.')
