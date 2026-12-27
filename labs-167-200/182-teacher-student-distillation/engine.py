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
    rng=random.Random(182);temperature=1+s*.5
    train=[(rng.uniform(-2,2),rng.uniform(-2,2)) for _ in range(160)];test=[(rng.uniform(-2,2),rng.uniform(-2,2)) for _ in range(100)]
    teacher=lambda x:sigmoid(2*x[0]-1.4*x[1]+.8*x[0]*x[1]);hard=[int(rng.random()<teacher(x)) for x in train];soft=[sigmoid((2*x[0]-1.4*x[1]+.8*x[0]*x[1])/temperature) for x in train];wh=[0.,0.,0.];ws=[0.,0.,0.];rows=[];points=[]
    for epoch in range(1,61):
        for w,labels in ((wh,hard),(ws,soft)):
            g=[0.,0.,0.]
            for x,y in zip(train,labels):
                z=[*x,1];err=sigmoid(dot(w,z))-y
                for j in range(3):g[j]+=err*z[j]/len(train)
            for j in range(3):w[j]-=.4*g[j]
        if epoch%5==0:
            h=mean((sigmoid(dot(wh,[*x,1]))-teacher(x))**2 for x in test);d=mean((sigmoid(temperature*dot(ws,[*x,1]))-teacher(x))**2 for x in test);rows.append((epoch,round(h,5),round(d,5)));points.append((str(epoch),h,d))
    assert len(rows)==12
    return result([('Student params','3','Logistic student coefficients'),('Temperature',str(temperature),'Soft targets'),('Hard target MSE',f'{rows[-1][1]:.5f}','Against teacher probabilities'),('Distilled MSE',f'{rows[-1][2]:.5f}','Temperature-adjusted output')],('Teacher probability MSE','Hard labels','Soft labels'),points,['Epoch','Hard MSE','Distilled MSE'],rows,'Teacher is a synthetic nonlinear probability rule. Trains real logistic student parameters with hard and softened teacher labels; no pretrained model or external framework.')
