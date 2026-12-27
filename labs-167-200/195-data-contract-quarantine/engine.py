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
    rng=random.Random(195);data=[{'event_id':f'E{i:03}','amount':round(rng.uniform(4,120),2),'currency':'USD','source':'demo'} for i in range(48)]
    for i in range(0,48,9-s):data[i]['amount']=-3
    for i in range(4,48,11):data[i].pop('currency')
    data[-1]['event_id']=data[-2]['event_id'];seen=set();counts=collections.Counter();rows=[];points=[]
    for i,r in enumerate(data):
        errors=[]
        if not isinstance(r.get('event_id'),str):errors.append('ID_TYPE')
        elif r['event_id'] in seen:errors.append('DUPLICATE_ID')
        if type(r.get('amount')) not in (int,float) or r.get('amount',-1)<0:errors.append('INVALID_AMOUNT')
        if r.get('currency') not in {'USD','EUR'}:errors.append('INVALID_CURRENCY')
        if r.get('source')!='demo':errors.append('SOURCE')
        seen.add(r.get('event_id'));counts.update(errors);rows.append((i+1,r.get('event_id','missing'),r.get('amount','missing'),r.get('currency','missing'),'Quarantine' if errors else 'Accept',', '.join(errors) or 'None'));points.append((str(i+1),1,int(not errors)))
    passed=sum(v[4]=='Accept' for v in rows);assert passed+sum(v[4]=='Quarantine' for v in rows)==len(data)
    return result([('Incoming records',str(len(data)),'Synthetic data contract'),('Accepted',str(passed),'Field and uniqueness checks'),('Quarantined',str(len(data)-passed),'No silent coercion'),('Violation categories',str(len(counts)),'Aggregated error codes')],('Data contract issues','Checks expected','Violations'),[(k,0,v) for k,v in sorted(counts.items())],['Row','ID','Amount','Currency','Decision','Violations'],rows,'Explicit schema/business rule and uniqueness checks on generated events; not Great Expectations, dbt or a deployed data-quality service.')
