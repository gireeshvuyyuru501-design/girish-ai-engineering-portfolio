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
    rng=random.Random(179);experts=6;tokens=120;capacity=20+s*4;logits=[[rng.random()+(.48 if j==0 else .15 if j==1 else 0) for j in range(experts)] for i in range(tokens)];naive=[0]*experts;balanced=[0]*experts;drop=0;penalty=0
    for scores in logits:
        naive[max(range(experts),key=lambda j:scores[j])]+=1
        candidates=[j for j in range(experts) if balanced[j]<capacity]
        if not candidates:drop+=1;continue
        best=max(candidates,key=lambda j:scores[j]-.60*(balanced[j]/capacity));balanced[best]+=1;penalty+=max(scores)-scores[best]
    rows=[(j,naive[j],balanced[j],capacity,max(0,naive[j]-capacity)) for j in range(experts)];assert sum(balanced)+drop==tokens and max(balanced)<=capacity
    return result([('Token routes',str(tokens),'Synthetic router logits'),('Peak expert load',str(max(balanced)),f'Naive peak {max(naive)}'),('Dropped tokens',str(drop),'Capacity constraint'),('Avg score tradeoff',f(penalty/max(1,tokens-drop)),'Top-choice score minus routed score')],('Tokens per expert','Unconstrained top-1','Capacity-balanced'),[(str(j),a,b) for j,a,b,c,d in rows],['Expert','Naive','Balanced','Capacity','Naive overload'],rows,'Greedy capacity-aware routing for synthetic logits; not a trained mixture-of-experts model or distributed expert execution.')
