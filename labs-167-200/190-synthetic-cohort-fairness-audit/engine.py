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
    rng=random.Random(190);data=[]
    for grp in (0,1):
        for i in range(200):
            label=int(rng.random()<.45);score=sigmoid(rng.gauss((1.25 if label else -1.15)+(-.55 if grp else .2),.9));data.append((grp,label,score))
    def evaluate(grp,t):
        d=[(y,p>=t) for g,y,p in data if g==grp];tp=sum(y and p for y,p in d);fp=sum(not y and p for y,p in d);fn=sum(y and not p for y,p in d);tn=len(d)-tp-fp-fn;return (tp/max(1,tp+fn),fp/max(1,fp+tn),(tp+fp)/len(d))
    threshold=.35+s*.10;rows=[];points=[]
    base=[evaluate(g,threshold) for g in (0,1)]
    for g in (0,1):
        for t in [.3,.4,.5,.6,.7]:
            tpr,fpr,rate=evaluate(g,t);rows.append((f'Cohort {g+1}',t,round(tpr,4),round(fpr,4),round(rate,4)))
    for i,name in enumerate(['True positive rate','False positive rate','Selection rate']):points.append((name,base[0][i]*100,base[1][i]*100))
    assert all(0<=r[2]<=1 and 0<=r[3]<=1 for r in rows)
    return result([('Cohort size','200 each','Synthetic evaluation groups'),('Shared threshold',f'{threshold:.2f}','One decision rule'),('TPR gap',f'{abs(base[0][0]-base[1][0])*100:.1f} pp','Absolute cohort difference'),('Selection gap',f'{abs(base[0][2]-base[1][2])*100:.1f} pp','Absolute cohort difference')],('Group audit (%)','Cohort 1','Cohort 2'),points,['Cohort','Threshold','TPR','FPR','Selection rate'],rows,'Synthetic cohort disparity audit; no demographic data, fairness guarantee, group-specific decision policy or real-world hiring/credit decisions.')
