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
    rng=random.Random(177);capacity=90+35*s;cache=collections.OrderedDict();used=0;rows=[];points=[];hits=0;evict=0;raw=0;saved=0
    # Each key describes an exact, immutable prefix; suffix tokens never cached here.
    for i in range(48):
        key=rng.choices(range(9),weights=[12,9,6,4,3,2,2,1,1])[0];prefix=12+key*4;suffix=rng.randint(5,15);raw+=prefix+suffix
        hit=key in cache
        if hit:
            hits+=1;saved+=prefix;cache.move_to_end(key)
        else:
            while cache and used+prefix>capacity:
                _,n=cache.popitem(last=False);used-=n;evict+=1
            if prefix<=capacity:cache[key]=prefix;used+=prefix
        work=suffix+(0 if hit else prefix);assert used<=capacity
        rows.append((i+1,key,prefix,suffix,'HIT' if hit else 'MISS',used,work));points.append((str(i+1),prefix+suffix,work))
    return result([('Prefix hit rate',pct(hits/48),'Exact-key LRU'),('Tokens reused',str(saved),'Synthetic prefill work avoided'),('Cache capacity',str(capacity),'Token budget'),('Evictions',str(evict),'Least recently used')],('Prefill token work per request','No cache','Cached'),points,['Request','Prefix ID','Prefix tokens','Suffix tokens','Cache','Resident tokens','Work tokens'],rows,'Token-level prefix-cache simulation with exact keys and LRU eviction; no model KV tensors, GPU memory measurement or live inference.')
