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
    rng=random.Random(191);prime=1000003;n=5+s;clients=[rng.randint(20,130) for _ in range(n)];masked=clients[:]
    for i in range(n):
        for j in range(i+1,n):
            mask=rng.randrange(prime);masked[i]=(masked[i]+mask)%prime;masked[j]=(masked[j]-mask)%prime
    aggregate=sum(masked)%prime;truth=sum(clients)%prime;dropout=sum(masked[:-1])%prime;rows=[(i+1,clients[i],masked[i],'Included') for i in range(n)];assert aggregate==truth
    return result([('Participants',str(n),'Synthetic scalar updates'),('Masked total',str(aggregate),'Pairwise masks cancel'),('Expected total',str(truth),'Unmasked sum modulo prime'),('Dropout sum',str(dropout),'Wrong if a participant leaves')],('Aggregation result','Expected total','Masked computation'),[('All clients',truth,aggregate),('Drop last',sum(clients[:-1])%prime,dropout)],['Client','Synthetic value','Masked value','Participation'],rows,'Pedagogical additive pairwise mask cancellation with a deterministic PRNG and visible original inputs. Not cryptographically secure; no key exchange, privacy claim or dropout recovery.')
