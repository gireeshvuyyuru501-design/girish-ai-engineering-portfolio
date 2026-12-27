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
    rng=random.Random(197);sequences=[]
    for i in range(180):
        values=[rng.choice([-1,1]) for _ in range(5)];target=values[0]*.9+values[-1]*.2>0;sequences.append((values,int(target)))
    train=sequences[:140];test=sequences[140:];wx=.3;wh=.7;wo=.25;b=0.;rows=[];points=[]
    def forward(xs):
        h=[0.]
        for x in xs:h.append(math.tanh(wx*x+wh*h[-1]))
        return h,sigmoid(wo*h[-1]+b)
    for epoch in range(1,12+s*4):
        for xs,y in train:
            h,p=forward(xs);dz=p-y;gwo=dz*h[-1];gb=dz;dh=dz*wo;gx=gh=0.
            for t in range(len(xs),0,-1):
                da=dh*(1-h[t]*h[t]);gx+=da*xs[t-1];gh+=da*h[t-1];dh=da*wh
            clip=lambda x:max(-2,min(2,x))
            wx-=.065*clip(gx);wh-=.065*clip(gh);wo-=.065*clip(gwo);b-=.065*clip(gb)
        if epoch%3==0:
            preds=[forward(xs)[1] for xs,y in test];loss=-mean(y*math.log(max(p,1e-9))+(1-y)*math.log(max(1-p,1e-9)) for p,(_,y) in zip(preds,test));acc=accuracy([int(p>=.5) for p in preds],[y for xs,y in test]);rows.append((epoch,round(loss,4),round(acc,4),round(wh,4)));points.append((str(epoch),50,acc*100))
    assert all(0<=row[2]<=1 for row in rows)
    return result([('Training sequences','140','Five binary inputs'),('Trainable scalars','4','Recurrent + output weights'),('Holdout accuracy',pct(rows[-1][2]),'BPTT-trained tiny RNN'),('Cross entropy',f(rows[-1][1]),'Synthetic memory task')],('Holdout accuracy (%)','Balanced chance','RNN'),points,['Epoch','Log loss','Accuracy','Recurrent weight'],rows,'Trains a single-hidden-state tanh recurrent network using backpropagation through time and clipped SGD. Tiny capacity may underfit; not LSTM, PyTorch or language-model training.')
