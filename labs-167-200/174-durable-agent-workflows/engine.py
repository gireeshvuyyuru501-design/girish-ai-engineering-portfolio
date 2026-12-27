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
    rows=[];points=[];done=0;attempts=0
    with tempfile.TemporaryDirectory() as tmp:
        path=pathlib.Path(tmp)/'state.sqlite';conn=sqlite3.connect(path);conn.execute('create table jobs(id integer primary key, attempt integer, status text)');conn.executemany('insert into jobs values(?,0,?)',[(i,'pending') for i in range(12)]);conn.commit();conn.close()
        for i in range(12):
            for _ in range(4):
                conn=sqlite3.connect(path);attempt,status=conn.execute('select attempt,status from jobs where id=?',(i,)).fetchone()
                if status=='done':conn.close();break
                attempt+=1;attempts+=1;status='done' if attempt>i%(s+2) else 'retry';conn.execute('update jobs set attempt=?,status=? where id=?',(attempt,status,i));conn.commit();conn.close()
            conn=sqlite3.connect(path);a,status=conn.execute('select attempt,status from jobs where id=?',(i,)).fetchone();conn.close();done+=status=='done';rows.append((i,a,status,'Persisted'));points.append((str(i),1,a))
    assert done<=12 and attempts>=12
    return result([('Jobs','12','SQLite durable state'),('Completed',str(done),'Four-attempt cap'),('Attempts',str(attempts),'Reopen database each attempt'),('Retries',str(attempts-12),'Simulated intermittent errors')],('Execution attempts per job','Minimum','Actual'),points,['Job','Attempts','Final state','Persistence'],rows,'Durable local state and idempotent completion with simulated retry failures. Not a Temporal cluster or PydanticAI agent.')
