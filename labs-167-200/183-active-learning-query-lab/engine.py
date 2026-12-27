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
    rng=random.Random(183);pool=[(rng.uniform(-2,2),rng.uniform(-2,2)) for _ in range(200)];label=lambda x:int(1.4*x[0]-.9*x[1]+.2>0);test=[(rng.uniform(-2,2),rng.uniform(-2,2)) for _ in range(180)];initial=12;k=4+s;active=list(range(initial));random_set=active[:];rows=[];points=[]
    def fit(ids):
        w=[0.,0.,0.]
        for _ in range(45):
            g=[0.,0.,0.]
            for i in ids:
                z=[*pool[i],1];e=sigmoid(dot(w,z))-label(pool[i])
                for j in range(3):g[j]+=e*z[j]/len(ids)
            for j in range(3):w[j]-=.5*g[j]
        return w
    for step in range(9):
        wa,wr=fit(active),fit(random_set);a=accuracy([int(sigmoid(dot(wa,[*x,1]))>=.5) for x in test],[label(x) for x in test]);b=accuracy([int(sigmoid(dot(wr,[*x,1]))>=.5) for x in test],[label(x) for x in test]);rows.append((step,len(active),round(b,4),round(a,4)));points.append((str(len(active)),100*b,100*a))
        remaining=[i for i in range(len(pool)) if i not in active];active+=sorted(remaining,key=lambda i:abs(sigmoid(dot(wa,[*pool[i],1]))-.5))[:k]
        random_set+=rng.sample([i for i in range(len(pool)) if i not in random_set],k)
    assert len(set(active))==len(active) and len(active)==len(random_set)
    return result([('Initial labels',str(initial),'Shared seed set'),('Label budget',str(rows[-1][1]),f'{k} per round'),('Active accuracy',pct(rows[-1][3]),'Uncertainty queries'),('Random accuracy',pct(rows[-1][2]),'Equal label budget')],('Holdout accuracy (%)','Random queries','Uncertainty queries'),points,['Round','Labels','Random accuracy','Active accuracy'],rows,'Real logistic regression fit and uncertainty sampling on synthetic separable data; oracle labels are simulated, no annotation service.')
