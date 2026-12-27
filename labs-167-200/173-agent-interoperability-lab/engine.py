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
    agents={'billing':{'invoice','refund'},'support':{'question','ticket'},'review':{'approval','audit'}};tasks=['invoice','audit','refund','question','ticket','approval','unknown']*(2+s);rows=[];points=[];success=0
    for i,kind in enumerate(tasks):
        msg={'id':f'T{i+1:03}','kind':kind,'payload':{'demo':True}};serialized=json.dumps(msg);decoded=json.loads(serialized);dest=next((a for a,skills in agents.items() if decoded['kind'] in skills),None);ok=dest is not None;success+=ok;status='completed' if ok else 'unsupported';rows.append((msg['id'],kind,dest or 'none',status,len(serialized)));points.append((str(i+1),1,int(ok)))
    assert success==len(tasks)-tasks.count('unknown')
    return result([('Agents','3','Capability registry'),('Tasks',str(len(tasks)),'JSON message envelope'),('Successful routing',pct(success/len(tasks)),'Known capabilities'),('Unsupported',str(len(tasks)-success),'Explicit terminal status')],('Task delegation outcomes','Submitted','Handled'),points,['Task ID','Kind','Agent','Status','JSON chars'],rows,'Local capability-based message routing; illustrative protocol envelope, not compliant A2A, MCP or Google ADK.')
