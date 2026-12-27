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
    rng=random.Random(184);pairs=[];test=[]
    for i in range(240):
        same=i%2==0;anchor=[rng.uniform(-1,1),rng.uniform(-1,1),rng.uniform(-1,1)];other=[anchor[0]+rng.gauss(0,.15) if same else anchor[0]+rng.choice([-1,1])*.85,anchor[1]+rng.gauss(0,.8),anchor[2]+rng.gauss(0,.8)];(pairs if i<180 else test).append(([a-b for a,b in zip(anchor,other)],same))
    w=[1.,1.,1.];margin=.75+.25*s;rows=[];points=[]
    def loss(data,weights):return mean(dot(weights,[v*v for v in d]) if same else max(0,margin-dot(weights,[v*v for v in d])) for d,same in data)
    base=loss(test,w)
    for epoch in range(1,41):
        grad=[0.]*3
        for d,same in pairs:
            v=[x*x for x in d];dist=dot(w,v);factor=1 if same else -1 if dist<margin else 0
            for j in range(3):grad[j]+=factor*v[j]/len(pairs)
        w=[max(.02,min(4,w[j]-.12*grad[j])) for j in range(3)]
        if epoch%4==0:val=loss(test,w);rows.append((epoch,*[round(a,3) for a in w],round(val,4)));points.append((str(epoch),base,val))
    assert all(v>0 for v in w)
    return result([('Training pairs','180','Pairwise contrastive hinge'),('Learned signal weight',f(w[0]),'Feature 1'),('Mean noise weight',f(mean(w[1:])),'Features 2 and 3'),('Holdout loss',f(loss(test,w)),f'Initial {base:.3f}')],('Contrastive objective on holdout','Initial','Learned metric'),points,['Epoch','Weight A','Weight B','Weight C','Holdout loss'],rows,'Learns nonnegative diagonal distance weights from synthetic positive/negative pairs; not a deep contrastive encoder.')
