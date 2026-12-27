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
    triples={('Alice','manages','Bob'),('Bob','manages','Cara'),('Cara','manages','Dev'),('Alice','type','Employee'),('Bob','type','Employee'),('Cara','type','Employee'),('Dev','type','Employee')};
    if s>=2:triples.add(('Dev','manages','Eli'))
    if s>=3:triples.add(('Eli','type','Employee'))
    edges={(a,b) for a,r,b in triples if r=='manages'};closure=set(edges)
    while True:
        new=closure|{(a,d) for a,b in closure for c,d in closure if b==c};
        if new==closure:break
        closure=new
    employees={a for a,r,b in triples if r=='type' and b=='Employee'};violations=[(a,b) for a,b in sorted(edges) if a not in employees or b not in employees];rows=[(a,b,'Asserted' if (a,b) in edges else 'Inferred','OK' if a in employees and b in employees else 'Missing Employee type') for a,b in sorted(closure)];assert edges<=closure
    return result([('Asserted relations',str(len(edges)),'Management edges'),('Inferred relations',str(len(closure-edges)),'Transitive closure'),('Constraint violations',str(len(violations)),'Both endpoints need Employee type'),('Facts',str(len(triples)),'Triple tuples')],('Relations by source','Asserted','Closure'),[(a,sum(x==a for x,y in edges),sum(x==a for x,y in closure)) for a in sorted({x for x,y in edges})],['Manager','Reports to manager','Source','Validation'],rows,'Python triple tuples with transitive closure and custom validation, not RDFLib or SHACL conformance.')
