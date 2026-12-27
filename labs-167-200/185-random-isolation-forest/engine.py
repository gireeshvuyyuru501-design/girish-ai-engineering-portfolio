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
    rng=random.Random(185);normal=[(rng.gauss(0,1),rng.gauss(0,1)) for _ in range(130)];outliers=[(rng.uniform(4,7),rng.uniform(4,7)) for _ in range(14)];data=normal+outliers;depth=7;trees=28
    def build(indices,level):
        if len(indices)<=1 or level>=depth:return ('leaf',len(indices))
        dim=rng.randrange(2);lo=min(data[i][dim] for i in indices);hi=max(data[i][dim] for i in indices)
        if lo==hi:return ('leaf',len(indices))
        split=rng.uniform(lo,hi);left=[i for i in indices if data[i][dim]<split];right=[i for i in indices if data[i][dim]>=split]
        if not left or not right:return ('leaf',len(indices))
        return (dim,split,build(left,level+1),build(right,level+1))
    forest=[build(rng.sample(range(len(data)),64),0) for _ in range(trees)]
    def path(t,x,d=0):
        if t[0]=='leaf':
            n=t[1];c=2*sum(1/i for i in range(1,n))-2*(n-1)/n if n>1 else 0;return d+c
        return path(t[2] if x[t[0]]<t[1] else t[3],x,d+1)
    c=2*sum(1/i for i in range(1,64))-2*63/64;scores=[2**(-mean(path(t,x) for t in forest)/c) for x in data];k=10+s*4;flags=set(sorted(range(len(data)),key=lambda i:scores[i],reverse=True)[:k]);truth=set(range(len(normal),len(data)));tp=len(flags&truth);rows=[(i,round(data[i][0],2),round(data[i][1],2),round(scores[i],4),'Outlier' if i in truth else 'Normal','Flag' if i in flags else 'Pass') for i in sorted(range(len(data)),key=lambda i:scores[i],reverse=True)]
    assert len(flags)==k
    return result([('Trees',str(trees),'Random isolation splits'),('Flagged',str(k),'Top anomaly scores'),('Precision',pct(tp/k),'Synthetic known outliers'),('Recall',pct(tp/len(truth)),'Synthetic known outliers')],('Mean anomaly score by label','Normal','Outlier'),[('Mean',mean(scores[:130]),mean(scores[130:])),('Max',max(scores[:130]),max(scores[130:]))],['ID','Feature 1','Feature 2','Score','Truth','Decision'],rows,'From-scratch isolation forest-style ensemble with expected leaf path correction and synthetic outliers; no production fraud detection or sklearn dependency.')
