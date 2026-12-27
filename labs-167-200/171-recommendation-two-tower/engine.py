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
    r=random.Random(171);items=[[r.random() for _ in range(5)] for _ in range(80)];users=[[r.random() for _ in range(5)] for _ in range(30)];rows=[];points=[];hits=basehits=0;k=3+s
    def norm(v):return [x/math.sqrt(dot(v,v)) for x in v]
    for i,u in enumerate(users):
        relevant=max(range(len(items)),key=lambda j:dot(u,items[j]));rank=sorted(range(len(items)),key=lambda j:dot(norm(u),norm(items[j])),reverse=True)[:k];baseline=list(range(k));hit=relevant in rank;hits+=hit;basehits+=relevant in baseline;rows.append((i,relevant,','.join(map(str,rank)),str(hit)));points.append((str(i),int(relevant in baseline),int(hit)))
    assert 0<=hits<=len(users)
    return result([('Users','30','Synthetic preference vectors'),('Catalog','80','Synthetic item vectors'),(f'Recall@{k}',pct(hits/len(users)),'Cosine retrieval'),('Baseline recall',pct(basehits/len(users)),'Fixed first-k items')],('Relevant item retrieved (1/0)','Fixed list','Cosine top-k'),points,['User','Relevant ID','Retrieved IDs','Hit'],rows,'Two independently supplied embedding sets and cosine retrieval; not trained two-tower neural encoders or TensorFlow Recommenders.')
