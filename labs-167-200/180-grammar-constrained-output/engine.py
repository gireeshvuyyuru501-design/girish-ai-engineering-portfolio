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
    rng=random.Random(180);fields=[('{',),('"status"',),(':',),('"ok"','"review"','"error"'),(',',),('"priority"',),(':',),('1','2','3'),('}',)]
    vocab=list(dict.fromkeys(t for field in fields for t in field))+['BAD','[',']','false','"extra"'];rows=[];points=[];rawok=0;valid=0;rejected=0
    for i in range(36):
        unconstrained=[];constrained=[]
        for allowed in fields:
            scores={x:rng.random()+((.20*s) if x in allowed else 0) for x in vocab};raw=max(scores,key=scores.get);con=max(allowed,key=scores.get);unconstrained.append(raw);constrained.append(con);rejected+=raw not in allowed
        def ok(txt):
            try:
                v=json.loads(txt);return isinstance(v,dict) and set(v)=={'status','priority'} and v['status'] in ('ok','review','error') and type(v['priority']) is int and 1<=v['priority']<=3
            except (ValueError,TypeError):return False
        raw=''.join(unconstrained);fixed=''.join(constrained);a,b=ok(raw),ok(fixed);rawok+=a;valid+=b;rows.append((i+1,raw,fixed,'Valid' if a else 'Invalid','Valid' if b else 'Invalid'));points.append((str(i+1),int(a),int(b)))
    assert valid==36
    return result([('Schema validity',pct(valid/36),'Finite token grammar'),('Unconstrained validity',pct(rawok/36),'Argmax without grammar'),('Invalid choices blocked',str(rejected),'Token masks'),('Attempts','36','Synthetic scores')],('Valid output (1/0)','Free argmax','Grammar mask'),points,['Sample','Unconstrained text','Masked JSON','Free validity','Masked validity'],rows,'Finite grammar-constrained token selection with JSON validation. Not a general JSON Schema decoder or an LLM inference API.')
