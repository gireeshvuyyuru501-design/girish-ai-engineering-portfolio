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
    rng=random.Random(199);traces=[]
    for i in range(180):
        failure=rng.random()<.08;lat=round(max(1,rng.gauss(380 if failure else 120,55)),1);traces.append((i,lat,failure,rng.random()))
    budget=20+s*10;random_sample={t[0] for t in sorted(traces,key=lambda x:x[3])[:budget]};priority={t[0] for t in sorted(traces,key=lambda x:(x[2],x[1]),reverse=True)[:budget]};errors={i for i,lat,err,u in traces if err};rows=[(i,lat,'Error' if err else 'OK','Retained' if i in random_sample else 'Drop','Retained' if i in priority else 'Drop') for i,lat,err,u in sorted(traces,key=lambda t:(t[2],t[1]),reverse=True)];assert len(priority)==len(random_sample)==budget
    return result([('Trace budget',str(budget),'Same size per sampler'),('Random error capture',pct(len(errors&random_sample)/max(1,len(errors))),'Seeded uniform sample'),('Tail error capture',pct(len(errors&priority)/max(1,len(errors))),'Error-first policy'),('Total errors',str(len(errors)),'Synthetic traces')],('Traces retained','Random','Priority tail'),[('Errors',len(errors&random_sample),len(errors&priority)),('Successful',budget-len(errors&random_sample),budget-len(errors&priority))],['Trace ID','Latency ms','Status','Random sample','Priority sample'],rows,'Offline tail-priority selection over synthetic completed traces. Deliberate biased sample, not OpenTelemetry Collector deployment or population latency estimator.')
