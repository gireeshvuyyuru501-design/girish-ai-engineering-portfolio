"""Measure H2D transfer and device bandwidth separately using CUDA events."""
import json
import statistics
import torch

def measure(name, fn, nbytes):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    times = []
    with torch.cuda.nvtx.range(name):
        for _ in range(30):
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
    ms = statistics.median(times)
    return dict(median_ms=ms,effective_GB_s=nbytes/ms/1e6)

if __name__=="__main__":
    host = torch.ones(4096,4096,pin_memory=True)
    a,b = host.cuda(),host.cuda()
    size = host.numel()*host.element_size()
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(),
        h2d=measure("H2D",lambda:a.copy_(host,non_blocking=True),size),
        device_copy=measure("D2D",lambda:b.copy_(a),size*2)),indent=2))
