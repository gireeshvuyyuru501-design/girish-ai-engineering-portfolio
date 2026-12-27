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
    r=random.Random(170);rows=[];points=[];exposed=0;pop=0;high=0
    for y in range(12):
        rate=0;people=0
        for x in range(12):
            elevation=2+abs(x-5)*.8+y*.16+r.random();water=3.3+s*.7;depth=max(0,water-elevation);population=r.randrange(5,80);pop+=population
            if depth>0:exposed+=population;people+=population;rate+=1
            if depth>1:high+=1
        rows.append((y,rate,people,round(water,2)));points.append((str(y),12,rate))
    assert exposed<=pop and high<=144
    return result([('Raster cells','144','Synthetic elevation grid'),('Exposed population',str(exposed),'Cells below water level'),('Population share',pct(exposed/pop),'Synthetic population counts'),('High-depth cells',str(high),'Depth > 1 model unit')],('Grid exposure by row','Total cells','Inundated cells'),points,['Raster row','Wet cells','Exposed people','Water level'],rows,'Toy bathtub flood model over synthetic grid; no actual geography, connectivity, hydrology, Rasterio or GeoPandas. Not for real safety decisions.')
