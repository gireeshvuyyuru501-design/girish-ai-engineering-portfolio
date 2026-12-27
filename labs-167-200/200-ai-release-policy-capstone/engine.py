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
    rng=random.Random(200);rows=[];points=[];mode='canary';bad=0;rollbacks=0;holds=0;approved=0;lat_limit=260;err_limit=.04
    for i in range(36):
        incident=10<=i<13+s or 25<=i<27;lat=round(rng.gauss(340 if incident else 170,20),1);err=max(0,rng.gauss(.08 if incident else .012,.006));risk=lat>lat_limit or err>err_limit;bad=bad+1 if risk else 0;approval=i in (18,33);before=mode
        if mode in ('canary','active') and bad>=2:mode='rollback';rollbacks+=1;action='Rollback simulated'
        elif mode=='rollback' and not risk:mode='hold';holds+=1;action='Hold for approval'
        elif mode=='hold' and approval and not risk:mode='canary';approved+=1;action='Approval accepted'
        elif mode=='canary' and not risk and i%4==0:mode='active';action='Promote simulated'
        else:action='No change'
        rows.append((i+1,lat,round(100*err,2),'Breach' if risk else 'OK',before,action,mode,'Yes' if approval else 'No'));points.append((str(i+1),lat_limit,lat))
    assert all(r[7]=='Yes' for r in rows if r[5]=='Approval accepted')
    return result([('Rollback actions',str(rollbacks),'Two consecutive breaches'),('Approval holds',str(holds),'Manual release gate'),('Accepted approvals',str(approved),'Synthetic authorization fixtures'),('Final state',mode.upper(),'State machine')],('Latency monitoring (ms)','Policy limit','Synthetic observations'),points,['Window','Latency ms','Error %','Risk','Prior state','Action','Next state','Approval'],rows,'End-to-end simulated model release observability and policy state machine, with explicit approval gates. No live deployment, production credentials, or autonomous infrastructure changes.')
