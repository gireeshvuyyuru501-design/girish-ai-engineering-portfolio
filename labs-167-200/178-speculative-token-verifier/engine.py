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
    rng=random.Random(178);target=[.42,.28,.16,.09,.05];drafts=[[.22,.25,.22,.18,.13],[.36,.30,.18,.10,.06],[.42,.28,.16,.09,.05]];draft=drafts[s-1];n=4000;accepted=0;counts=[0]*5;rows=[];points=[]
    residual=[max(0,p-q) for p,q in zip(target,draft)]
    for i in range(n):
        tok=rng.choices(range(5),weights=draft)[0]
        if rng.random()<min(1,target[tok]/draft[tok]):accepted+=1;out=tok
        else:out=rng.choices(range(5),weights=residual)[0]
        counts[out]+=1
    for k,(p,q,c) in enumerate(zip(target,draft,counts)):
        empirical=c/n;rows.append((k,round(p,3),round(q,3),c,round(empirical,4),round(abs(empirical-p),4)));points.append((str(k),p*100,empirical*100))
    tv=sum(abs(c/n-p) for c,p in zip(counts,target))/2;assert sum(counts)==n
    return result([('Draft acceptance',pct(accepted/n),'Acceptance/rejection sampling'),('Expected acceptance',pct(sum(min(p,q) for p,q in zip(target,draft))),'Analytic overlap'),('Distribution error',f'{tv:.4f}','Total variation'),('Generated tokens',str(n),'Toy categorical draws')],('Output token share (%)','Target','Empirical corrected'),points,['Token','Target p','Draft q','Count','Observed p','Abs error'],rows,'Implements single-token speculative verification via min(1,p/q) and residual sampling. Does not run neural models or claim wall-clock speedup.')
