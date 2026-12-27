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
    rng=random.Random(189);n=600;labels=[int(rng.random()<.09) for _ in range(n)];scores=[sigmoid(rng.gauss(1.1 if y else -1.4,.95)) for y in labels];cost_fn=5*s;rows=[];points=[]
    for i in range(1,20):
        t=i/20;pred=[x>=t for x in scores];tp=sum(y and p for y,p in zip(labels,pred));fp=sum(not y and p for y,p in zip(labels,pred));fn=sum(y and not p for y,p in zip(labels,pred));tn=n-tp-fp-fn;precision=tp/max(1,tp+fp);recall=tp/max(1,tp+fn);cost=fp+cost_fn*fn;rows.append((t,tp,fp,fn,tn,round(precision,4),round(recall,4),cost));points.append((f'{t:.2f}',100*precision,100*recall))
    best=min(rows,key=lambda r:r[-1]);assert all(sum(r[1:5])==n for r in rows)
    return result([('Positive prevalence',pct(mean(labels)),'Synthetic rare events'),('Selected threshold',str(best[0]),'Min weighted error cost'),('Chosen precision',pct(best[5]),'Synthetic evaluation'),('Chosen recall',pct(best[6]),f'False negative cost {cost_fn}× false positive')],('Threshold sweep (%)','Precision','Recall'),points,['Threshold','TP','FP','FN','TN','Precision','Recall','Weighted cost'],rows,'Decision threshold sweep on generated score distributions, not fitted fraud or safety model. Threshold selected on evaluation fixture, not an independent deployment holdout.')
