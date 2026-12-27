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
    rng=random.Random(194);reference=[rng.gauss(0,1) for _ in range(500)];current=[rng.gauss(.30*s,1+.10*s) for _ in range(500)];bins=[-math.inf,-2,-1,-.5,0,.5,1,2,math.inf];rows=[];points=[];psi=0.;js=0.
    for i,(lo,hi) in enumerate(zip(bins,bins[1:])):
        a=(sum(lo<=v<hi for v in reference)+.5)/(len(reference)+4);b=(sum(lo<=v<hi for v in current)+.5)/(len(current)+4);term=(b-a)*math.log(b/a);m=(a+b)/2;psi+=term;js+=(a*math.log(a/m)+b*math.log(b/m))/2;label=f'{lo}…{hi}';rows.append((label,round(a,4),round(b,4),round(term,4)));points.append((str(i+1),100*a,100*b))
    vals=sorted(set(reference+current));ks=max(abs(sum(v<=x for v in reference)/len(reference)-sum(v<=x for v in current)/len(current)) for x in vals);assert psi>=0 and 0<=ks<=1
    return result([('PSI',f(psi),'Smoothed shared bins'),('Jensen–Shannon',f(js),'Natural log divergence'),('KS distance',f(ks),'Maximum ECDF gap'),('Decision','Review' if psi>.2 else 'Monitor','Illustrative PSI threshold')],('Feature distribution (%)','Reference','Current'),points,['Bin range','Ref proportion','Current proportion','PSI contribution'],rows,'Computes PSI, Jensen–Shannon divergence and KS statistic on seeded normal samples; no drift significance test or automatic production remediation.')
