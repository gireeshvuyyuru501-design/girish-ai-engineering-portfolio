import json
from pathlib import Path
from lab.serve import generate, ort

session = ort.InferenceSession("run/repository/curator/1/model.onnx",providers=["CPUExecutionProvider"])
results = []
for line in Path("run/heldout.jsonl").read_text().splitlines():
    r = json.loads(line)
    completion = generate(session,r["instruction"])
    results.append(dict(**r,prediction=completion,exact=completion==r["output"]))
Path("run/predictions.json").write_text(json.dumps(results,indent=2))
matches = sum(r["exact"] for r in results)
print(json.dumps(dict(exact=matches,total=len(results),can_promote=matches==len(results)),indent=2))
