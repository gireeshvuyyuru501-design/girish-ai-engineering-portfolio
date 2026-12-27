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
    rng=random.Random(181);n=110;vectors=[(rng.uniform(-8,8),rng.uniform(-8,8)) for _ in range(n)];dist=lambda a,b:sum((x-y)**2 for x,y in zip(a,b));neighbors=[]
    for i,v in enumerate(vectors):neighbors.append(sorted((j for j in range(n) if j!=i),key=lambda j:dist(v,vectors[j]))[:6])
    width=3+s*3;rows=[];points=[];recalls=[];visits=[]
    for t in range(32):
        q=(rng.uniform(-8,8),rng.uniform(-8,8));exact=sorted(range(n),key=lambda j:dist(q,vectors[j]))[:3]
        visited={0,n//2,n-1};frontier=[(dist(q,vectors[j]),j) for j in visited];heapq.heapify(frontier);visited_count=0
        while frontier and visited_count<width:
            _,j=heapq.heappop(frontier);visited_count+=1
            for k in neighbors[j]:
                if k not in visited:visited.add(k);heapq.heappush(frontier,(dist(q,vectors[k]),k))
        pred=sorted(visited,key=lambda j:dist(q,vectors[j]))[:3];r=len(set(pred)&set(exact))/3;recalls.append(r);visits.append(len(visited));rows.append((t+1,str(exact),str(pred),round(r,3),len(visited)));points.append((str(t+1),n,len(visited)))
    assert all(0<x<=n for x in visits)
    return result([('Recall@3',pct(mean(recalls)),'Against exact scan'),('Avg candidates',f'{mean(visits):.1f}',f'Full scan {n}'),('Search expansion budget',str(width),'Best-first graph traversal'),('Vectors',str(n),'Synthetic 2-D fixture')],('Distance candidates per query','Full scan','Graph search'),points,['Query','Exact IDs','Approximate IDs','Recall@3','Candidates'],rows,'Single-layer proximity graph with bounded best-first approximate search; not HNSW hierarchy, a production vector DB or measured serving latency.')
