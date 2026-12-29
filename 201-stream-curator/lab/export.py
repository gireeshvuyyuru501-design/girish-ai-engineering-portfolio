"""Export fixed-shape next-token logits and check CPU serving parity."""
from pathlib import Path
import json
import torch
import onnx
import onnxruntime as ort
import numpy as np
from transformers import GPT2LMHeadModel
from lab.train import SEP, PAD


class NextToken(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids):
        logits = self.model(input_ids=ids).logits
        last = (ids!=PAD).sum(dim=1,keepdim=True)-1
        return torch.gather(logits,1,last.unsqueeze(-1).expand(-1,1,259)).squeeze(1)


def main():
    torch.set_num_threads(1)
    model = NextToken(GPT2LMHeadModel.from_pretrained("run/model",local_files_only=True,
                                                     attn_implementation="eager")).eval()
    path = Path("run/repository/curator/1/model.onnx")
    path.parent.mkdir(parents=True,exist_ok=True)
    x = torch.tensor([[65,SEP]+[PAD]*126],dtype=torch.int32)
    torch.onnx.export(model,x,str(path),input_names=["ids"],output_names=["logits"],opset_version=18,external_data=False)
    onnx.checker.check_model(str(path))
    sess = ort.InferenceSession(str(path),providers=["CPUExecutionProvider"])
    errors = []
    for sample in Path("run/heldout.jsonl").read_text().splitlines():
        seq = list(json.loads(sample)["instruction"].encode()[:76])+[SEP]
        ids = np.array([seq+[PAD]*(128-len(seq))],dtype=np.int32)
        with torch.no_grad():
            ref = model(torch.from_numpy(ids)).numpy()
        pred = sess.run(None,{"ids":ids})[0]
        np.testing.assert_allclose(pred,ref,rtol=1e-4,atol=1e-4)
        errors.append(float(np.max(np.abs(pred-ref))))
    (path.parent.parent/"config.pbtxt").write_text('''name: "curator"
platform: "onnxruntime_onnx"
max_batch_size: 0
input [{name: "ids" data_type: TYPE_INT32 dims: [1,128]}]
output [{name: "logits" data_type: TYPE_FP32 dims: [1,259]}]
''')
    print(json.dumps(dict(prompts=len(errors),max_abs_error=max(errors)),indent=2))


if __name__ == "__main__":
    main()
