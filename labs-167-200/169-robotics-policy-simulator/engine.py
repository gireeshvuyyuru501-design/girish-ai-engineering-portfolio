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
    dt=.05;target=1.0;rows=[];points=[];configs=[]
    for gain in [1.5,3,5,8,12]:
        pos=vel=0.;errors=[]
        for step in range(120):
            u=max(-4,min(4,gain*(target-pos)-(1+s*.25)*vel));vel+=dt*(u-.25*vel);pos+=dt*vel;errors.append(abs(target-pos))
        configs.append((gain,mean(errors),pos,abs(target-pos)))
    gain=min(configs,key=lambda v:v[1])[0];pos=vel=0.
    for step in range(120):
        u=max(-4,min(4,gain*(target-pos)-(1+s*.25)*vel));vel+=dt*(u-.25*vel);pos+=dt*vel
        if step%5==0:rows.append((round(step*dt,2),round(pos,3),round(vel,3),round(u,3)));points.append((str(round(step*dt,1)),target,pos))
    assert len(rows)==24
    return result([('Best gain',str(gain),'Grid search over 5 PD gains'),('Final error',f(abs(target-pos)),'1-D simulated position'),('Control limit','±4','Saturated acceleration'),('Duration','6 s','Numerical integration')],('Position trajectory','Target','Controller'),points,['Time s','Position','Velocity','Control'],rows,'Simple one-dimensional control simulation and gain selection; no MuJoCo, reinforcement-learning training or physical robot.')
