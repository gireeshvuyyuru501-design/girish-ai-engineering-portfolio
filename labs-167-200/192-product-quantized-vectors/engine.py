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
    rng=random.Random(192);data=[[rng.gauss(j*.25,1) for j in range(8)] for i in range(100)];k=2**s;codebooks=[];codes=[[] for _ in data];recon=[[] for _ in data]
    for start in range(0,8,2):
        points=[v[start:start+2] for v in data];centroids=[p[:] for p in rng.sample(points,k)]
        def nearest(p):return min(range(k),key=lambda j:sum((a-b)**2 for a,b in zip(p,centroids[j])))
        for _ in range(12):
            groups=[[] for _ in range(k)]
            for p in points:groups[nearest(p)].append(p)
            for j,g in enumerate(groups):
                if g:centroids[j]=[mean(v[d] for v in g) for d in range(2)]
        codebooks.append(centroids)
        for i,p in enumerate(points):index=nearest(p);codes[i].append(index);recon[i]+=centroids[index]
    errs=[mean((a-b)**2 for a,b in zip(v,u)) for v,u in zip(data,recon)];rows=[(i,str(codes[i]),round(errs[i],5)) for i in range(len(data))];bits=4*s;raw=100*8*32;payload=100*bits;bookbits=4*k*2*32;assert all(len(v)==8 for v in recon)
    return result([('Subquantizers','4','Two dimensions each'),('Codewords',str(k),'Lloyd k-means per subspace'),('Reconstruction MSE',f(mean(errs)),'Synthetic vector reconstruction'),('Estimated size ratio',f'{raw/(payload+bookbits):.2f}×','Bit-packed codes + float32 codebook')],('Vector reconstruction MSE','Exact','Quantized'),[(str(i),0,errs[i]) for i in range(0,100,4)],['Vector ID','Code indices','MSE'],rows,'Actual subspace product quantization with small k-means codebooks; theoretical bit-packed storage, no FAISS or measured ANN index benchmark.')
