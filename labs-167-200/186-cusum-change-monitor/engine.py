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
    rng=random.Random(186);n=100;change=52;shift=1.2+s*.3;data=[rng.gauss(0 if i<change else shift,.32) for i in range(n)];base=mean(data[:20]);threshold=2.5;cusum=0.;signals=[];rows=[];points=[]
    for i,x in enumerate(data):
        if i<20:score=0.
        else:
            cusum=max(0,cusum+x-base-.38);score=cusum
            if cusum>=threshold:signals.append(i);cusum=0.
        rows.append((i,round(x,3),round(base,3),round(score,3),'Alert' if i in signals else ''));points.append((str(i),threshold,score))
    post=[i for i in signals if i>=change];delay=post[0]-change if post else None
    return result([('True change index',str(change),'Synthetic mean shift'),('First post-change alarm',str(post[0]) if post else 'None','One-sided CUSUM'),('Detection delay',str(delay) if delay is not None else 'Not detected','Samples after change'),('Pre-change alarms',str(sum(i<change for i in signals)),'False alerts')],('CUSUM statistic and threshold','Threshold','CUSUM'),points[::3],['Index','Signal','Baseline','CUSUM','Alarm'],rows,'One-sided cumulative sum change detector with reset and synthetic signal, not a deployed telemetry alerting system.')
