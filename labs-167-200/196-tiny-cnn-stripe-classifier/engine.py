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
    rng=random.Random(196);samples=[]
    for i in range(120):
        y=i%2;im=[[rng.gauss(0,.22) for _ in range(8)] for _ in range(8)];a=rng.randrange(1,5);b=rng.randrange(1,5)
        for k in range(3):
            if y: im[a+k][b]+=1.1
            else:im[a][b+k]+=1.1
        samples.append((im,y))
    train=samples[:80];test=samples[80:];w=[rng.uniform(-.1,.1) for _ in range(9)];bias=0.;rows=[];points=[]
    def feature(im):
        patches=[[im[i+a][j+b] for a in range(3) for b in range(3)] for i in range(6) for j in range(6)];values=[dot(w,p) for p in patches];ix=max(range(len(values)),key=values.__getitem__);return values[ix],patches[ix]
    for epoch in range(1,9+s*3):
        for im,y in train:
            v,patch=feature(im);e=sigmoid(v+bias)-y
            for k in range(9):w[k]-=.08*e*patch[k]
            bias-=.08*e
        if epoch%2==0:
            pred=[sigmoid(feature(im)[0]+bias) for im,y in test];acc=accuracy([int(p>=.5) for p in pred],[y for im,y in test]);loss=-mean(y*math.log(max(1e-9,p))+(1-y)*math.log(max(1e-9,1-p)) for p,(_,y) in zip(pred,test));rows.append((epoch,round(loss,4),round(acc,4),round(bias,4)));points.append((str(epoch),50,acc*100))
    assert all(0<=row[2]<=1 for row in rows)
    return result([('Train images','80','Generated 8×8 stripe images'),('Trainable parameters','10','Shared 3×3 filter + bias'),('Holdout accuracy',pct(rows[-1][2]),'Global max pooling'),('Cross-entropy',f(rows[-1][1]),'Gradient training')],('Holdout accuracy (%)','Balanced chance','Trained CNN'),points,['Epoch','Log loss','Accuracy','Bias'],rows,'Small trained convolutional classifier with valid 3×3 convolution, max-pooling, logistic output and SGD; pure Python, not a library CNN or real vision dataset.')
