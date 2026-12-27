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
    rng=random.Random(188);x=[i/49 for i in range(50)];observed=[min(1,max(0,.12+.76*t+rng.gauss(0,.05*s+.04))) for t in x];blocks=[]
    for val in observed:
        blocks.append([val,1])
        while len(blocks)>1 and blocks[-2][0]/blocks[-2][1]>blocks[-1][0]/blocks[-1][1]:
            a,b=blocks[-2:];blocks[-2:]=[[a[0]+b[0],a[1]+b[1]]]
    fit=[total/count for total,count in blocks for _ in range(count)];truth=[.12+.76*t for t in x];rows=[(round(t,3),round(o,4),round(p,4),round(y,4)) for t,o,p,y in zip(x,observed,fit,truth)];assert len(fit)==len(x) and all(a<=b for a,b in zip(fit,fit[1:]))
    return result([('Input points','50','Sorted covariate'),('Monotone blocks',str(len(blocks)),'Pool-adjacent-violators'),('Raw MAE',f(mae(observed,truth)),'Against synthetic truth'),('Fitted MAE',f(mae(fit,truth)),'Monotone projection')],('Raw and monotone fitted values','Observed','Isotonic fit'),[(str(i),o,p) for i,(o,p) in enumerate(zip(observed,fit))],['x','Observed','Monotone fit','Known trend'],rows,'From-scratch isotonic regression via pool-adjacent-violators; illustrative monotonic constraints, not production calibration.')
