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
    nodes={'source':[],'validate':['source'],'features':['validate'],'train':['features'],'evaluate':['train','features'],'package':['train','evaluate'],'release':['package'],'docs':[]};cfg={'source':'fixture-v1','validate':'schema-v1','features':'mean-window-5','train':'linear-v1','evaluate':'mae-v1','package':'zip-v1','release':'manifest-v1','docs':'readme-v1'}
    def digest(config):
        out={}
        for node,deps in nodes.items():
            value=json.dumps([node,config[node],[(d,out[d]) for d in deps]],sort_keys=True);out[node]=hashlib.sha256(value.encode()).hexdigest()
        return out
    old=digest(cfg);modified=dict(cfg);target=['source','features','docs'][s-1];modified[target]+='-changed';new=digest(modified);invalid=[n for n in nodes if old[n]!=new[n]];rows=[(n,', '.join(nodes[n]) or 'none',old[n][:12],new[n][:12],'Rebuild' if n in invalid else 'Reuse') for n in nodes]
    assert target in invalid and all(n in invalid for n,deps in nodes.items() if any(d in invalid for d in deps))
    return result([('Lineage nodes',str(len(nodes)),'Deterministic DAG digest'),('Changed input',target,'Simulated version change'),('Rebuild required',str(len(invalid)),'Transitive invalidation'),('Reusable artifacts',str(len(nodes)-len(invalid)),'Digest unchanged')],('Artifact state','Available','Needs rebuild'),[(n,1,int(n in invalid)) for n in nodes],['Stage','Dependencies','Old digest','New digest','Decision'],rows,'Content-addressed DAG manifest with transitive rebuild decisions; hashes synthetic recipe strings, not full artifact bytes or a deployed MLflow/DVC pipeline.')
