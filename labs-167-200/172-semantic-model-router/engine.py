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
    r=random.Random(172);rows=[];points=[];basecost=cost=qual=0.;cut=.32+.1*s
    for i in range(36):
        difficulty=r.random();route='Large' if difficulty>cut else 'Small';c=.014 if route=='Large' else .003;expected=.96-.10*difficulty if route=='Large' else .93-.48*difficulty;basecost+=.014;cost+=c;qual+=expected;rows.append((i+1,round(difficulty,3),route,round(c,3),round(expected,3)));points.append((str(i+1),.014,c))
    assert cost<=basecost
    return result([('Modeled request cost',f'${cost:.3f}','Difficulty-based routing'),('Cost reduction',pct(1-cost/basecost),'Against always-large route'),('Expected quality',pct(qual/36),'Assumed response curve'),('Threshold',f(cut),'Synthetic difficulty')],('Modeled cost per request ($)','Always large','Routed'),points,['Request','Difficulty','Route','Cost $','Assumed quality'],rows,'Policy simulation; no LLM calls, real semantic classifier, DSPy or LiteLLM. Cost/quality values are assumptions.')
