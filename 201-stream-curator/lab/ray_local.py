"""Ray Train artifact loading and local ONNX inference, no Ray cluster."""
import json
from pathlib import Path
from ray.train import Checkpoint
from lab.serve import generate, ort

checkpoint = Checkpoint.from_directory(str(Path("run/repository/curator/1").resolve()))
with checkpoint.as_directory() as folder:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    model = ort.InferenceSession(str(Path(folder)/"model.onnx"),sess_options=opts,providers=["CPUExecutionProvider"])
    rows = json.loads(Path("run/predictions.json").read_text())
    assert len(rows)==24
    for row in rows:
        assert generate(model,row["instruction"]) == row["prediction"]
    print("Local Ray Train checkpoint matched all 24 recorded ONNX predictions")
