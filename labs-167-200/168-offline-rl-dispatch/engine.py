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
    r=random.Random(168);states=3;actions=3;q=[[0.]*actions for _ in range(states)];logged=[]
    for i in range(900):
        st=r.randrange(states);a=r.randrange(actions);reward=(3 if st==a else -2)+r.gauss(0,.4);nxt=(st+r.randrange(2))%states;logged.append((st,a,reward,nxt))
    for _ in range(5+s):
        for st,a,reward,nxt in logged[:700]:q[st][a]+=.08*(reward+.75*max(q[nxt])-q[st][a])
    best=[max(range(actions),key=lambda j:q[i][j]) for i in range(states)];held=logged[700:];baseline=mean(rw for st,a,rw,nxt in held);matches=[rw for st,a,rw,nxt in held if a==best[st]];rows=[(i,*[round(v,3) for v in q[i]],best[i],i) for i in range(states)];assert len(matches)>0
    return result([('Offline transitions','700','Logged random behavior'),('Holdout transitions','200','No policy rollouts'),('Matched reward',f(mean(matches)),f'{len(matches)} matched actions'),('Behavior reward',f(baseline),'Unfiltered holdout')],('Learned Q values by state','Action 0','Chosen action'),[(str(i),q[i][0],max(q[i])) for i in range(states)],['State','Q action 0','Q action 1','Q action 2','Greedy','Synthetic best'],rows,'Tabular Q-learning on static logged transitions; matched action reward is not a full off-policy return estimate. No TorchRL or Gymnasium.')
