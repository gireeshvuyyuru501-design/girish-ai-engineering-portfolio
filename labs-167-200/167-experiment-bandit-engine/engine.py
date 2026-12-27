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
    r=random.Random(167);q=[[0.5]*3 for _ in range(3)];counts=[[0]*3 for _ in range(3)];rewards=[];random_rewards=[];rows=[];points=[]
    for i in range(240):
        ctx=r.randrange(3);epsilon=.05*s;arm=r.randrange(3) if r.random()<epsilon else max(range(3),key=lambda j:q[ctx][j]);u=r.random();reward=int(u<(.75 if arm==ctx else .25));baseline=int(u<(.75 if r.randrange(3)==ctx else .25));counts[ctx][arm]+=1;q[ctx][arm]+=(reward-q[ctx][arm])/counts[ctx][arm];rewards.append(reward);random_rewards.append(baseline)
        if (i+1)%20==0:rows.append((i+1,pct(mean(random_rewards)),pct(mean(rewards)),sum(rewards)));points.append((str(i+1),100*mean(random_rewards),100*mean(rewards)))
    assert sum(map(sum,counts))==240
    return result([('Trials','240','Three contexts / three actions'),('Policy reward',pct(mean(rewards)),'Contextual epsilon-greedy'),('Random baseline',pct(mean(random_rewards)),'Shared random outcome draw'),('Exploration',pct(epsilon),'Fixed epsilon')],('Cumulative reward rate (%)','Random','Bandit'),points,['Trial','Random reward rate','Policy rate','Policy wins'],rows,'Tabular contextual bandit simulation; no external experiment traffic, Vowpal Wabbit or off-policy confidence interval.')
