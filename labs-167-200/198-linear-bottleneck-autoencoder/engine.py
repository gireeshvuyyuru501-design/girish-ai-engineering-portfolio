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
    rng=random.Random(198);data=[]
    for i in range(160):
        a,b=rng.uniform(-1,1),rng.uniform(-1,1);data.append([a,b,.6*a+.4*b+rng.gauss(0,.03),.8*a-.2*b+rng.gauss(0,.03)])
    train=data[:120];test=data[120:];enc=[[rng.uniform(-.25,.25) for j in range(4)] for k in range(2)];dec=[[rng.uniform(-.25,.25) for k in range(2)] for j in range(4)];rows=[];points=[]
    def forward(x):
        z=[dot(w,x) for w in enc];o=[dot(w,z) for w in dec];return z,o
    initial=mean(mean((a-b)**2 for a,b in zip(x,forward(x)[1])) for x in test)
    for epoch in range(1,20+s*5):
        for x in train:
            z,o=forward(x);err=[(a-b)/2 for a,b in zip(o,x)];dz=[sum(err[j]*dec[j][k] for j in range(4)) for k in range(2)]
            for j in range(4):
                for k in range(2):dec[j][k]-=.035*err[j]*z[k]
            for k in range(2):
                for j in range(4):enc[k][j]-=.035*dz[k]*x[j]
        if epoch%4==0:
            loss=mean(mean((a-b)**2 for a,b in zip(x,forward(x)[1])) for x in test);rows.append((epoch,round(loss,6)));points.append((str(epoch),initial,loss))
    assert rows[-1][1]<initial
    return result([('Input dimensions','4','Correlated synthetic vectors'),('Latent dimensions','2','Linear bottleneck'),('Initial test MSE',f'{initial:.5f}','Before training'),('Final test MSE',f'{rows[-1][1]:.5f}','Reconstruction loss')],('Autoencoder test MSE','Initial','Trained'),points,['Epoch','Test MSE'],rows,'Actual linear encoder/decoder parameters trained with manual backpropagation. A tiny reconstruction lab, not VAE, generative model or framework.')
