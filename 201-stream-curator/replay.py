import argparse
import json
import time
import urllib.request
from statistics import median
from math import ceil

def examples():
    domains = ["warehouse orders","wind turbines","support tickets","invoice payments","solar farms","freight shipments"]
    for i in range(240):
        name = domains[i%6]
        count = 10+i//6
        item = dict(instruction=f"Summarize {name} with {count} records and 2 exceptions.",
                    output=f"{name}: {count-2} normal, 2 exceptions.",quality=round(0.5+(i%50)/100,2))
        yield item
        if i%4 == 0:
            yield dict(item,instruction="  "+item["instruction"].upper(),quality=0.4)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--delay",type=float,default=0.5)
    args = p.parse_args()
    stream = list(examples())
    timings = []
    duplicates = 0
    for i in range(0,len(stream),15):
        payload = json.dumps(stream[i:i+15]).encode()
        with urllib.request.urlopen("http://127.0.0.1:8787/batch",payload,timeout=120) as resp:
            s = json.load(resp)
        timings.append(s["elapsed_ms"])
        duplicates += s["duplicates"]
        time.sleep(args.delay)
    print(json.dumps(dict(backend=s["backend"], batches=len(timings), received=len(stream),
                          duplicates=duplicates, unique=s["unique"], clusters=s["clusters"],
                          selected=len(s["selected"]),median_ms=median(timings),
                          p95_ms=sorted(timings)[ceil(.95*len(timings))-1]),indent=2))
