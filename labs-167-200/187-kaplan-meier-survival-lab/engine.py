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
    rng=random.Random(187);obs=[]
    for i in range(120):
        fail=math.ceil(rng.expovariate(.035+s*.008));censor=rng.randint(12,44);obs.append((min(fail,censor),fail<=censor))
    current=1.;rows=[];points=[];events=0;med=None
    for t in sorted(set(t for t,e in obs)):
        risk=sum(x>=t for x,e in obs);d=sum(x==t and e for x,e in obs);c=sum(x==t and not e for x,e in obs)
        if d:current*=1-d/risk;events+=d
        if med is None and current<=.5:med=t
        rows.append((t,risk,d,c,round(current,5)));points.append((str(t),100,100*current))
    assert all(a[4]>=b[4] for a,b in zip(rows,rows[1:]))
    return result([('Subjects','120','Synthetic failure/censor times'),('Events',str(events),'Observed failures'),('Right censored',str(len(obs)-events),'Excluded from later risk sets'),('Median event time',str(med) if med else 'Not reached','Kaplan–Meier')],('Estimated survival (%)','Initial survival','KM estimate'),points,['Time','At risk','Events','Censored','Survival'],rows,'Kaplan–Meier product-limit estimate for synthetic devices with right censoring; not clinical survival data or medical advice.')
