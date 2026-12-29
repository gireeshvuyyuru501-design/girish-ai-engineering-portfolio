"""Parallel CPU evaluation of exported ONNX model."""
import json
from pathlib import Path
import ray
from lab.serve import generate, ort

@ray.remote(num_cpus=1)
class Worker:
    def __init__(self, model):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(model,sess_options=opts,providers=["CPUExecutionProvider"])
    def check(self,row):
        return generate(self.session,row["instruction"]) == row["output"]

if __name__=="__main__":
    ray.init(_node_ip_address="127.0.0.1",num_cpus=2,include_dashboard=False,object_store_memory=100*1024**2)
    model = ray.put(Path("run/repository/curator/1/model.onnx").read_bytes())
    workers = [Worker.remote(model) for _ in range(2)]
    jobs = [workers[i%2].check.remote(json.loads(line))
            for i,line in enumerate(Path("run/heldout.jsonl").read_text().splitlines())]
    print("exact",sum(ray.get(jobs)),"of",len(jobs))
    ray.shutdown()
