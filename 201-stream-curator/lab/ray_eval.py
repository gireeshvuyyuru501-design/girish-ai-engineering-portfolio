"""Parallel CPU evaluation of exported ONNX model."""
import json
from pathlib import Path
import ray
from lab.serve import generate, ort

@ray.remote(num_cpus=1)
class Worker:
    def __init__(self, model):
        self.session = ort.InferenceSession(model,providers=["CPUExecutionProvider"])
    def check(self,row):
        return generate(self.session,row["instruction"]) == row["output"]

if __name__=="__main__":
    ray.init(num_cpus=2)
    model = ray.put(Path("run/repository/curator/1/model.onnx").read_bytes())
    workers = [Worker.remote(model) for _ in range(2)]
    jobs = [workers[i%2].check.remote(json.loads(line))
            for i,line in enumerate(Path("run/heldout.jsonl").read_text().splitlines())]
    print("exact",sum(ray.get(jobs)),"of",len(jobs))
    ray.shutdown()
