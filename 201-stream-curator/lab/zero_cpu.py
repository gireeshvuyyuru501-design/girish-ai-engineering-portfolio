"""Single-process DeepSpeed ZeRO-1 correctness test using Gloo and PyTorch AdamW."""
import os
import json
from pathlib import Path
import torch
import deepspeed
from transformers import GPT2LMHeadModel
from lab.train import pack, scores

if __name__ == "__main__":
    torch.set_num_threads(1)
    if int(os.environ["WORLD_SIZE"])!=1 or deepspeed.accelerator.get_accelerator().device_name()!="cpu":
        raise RuntimeError("run with DS_ACCELERATOR=cpu and one worker")
    # Use portable Gloo, disable the optional shared-memory extension.
    deepspeed.ops.__compatible_ops__["deepspeed_shm_comm"] = False
    deepspeed.init_distributed(dist_backend="gloo",auto_mpi_discovery=False)
    model = GPT2LMHeadModel.from_pretrained("run/model",local_files_only=True).train()
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-5)
    engine,_,_,_ = deepspeed.initialize(model=model,optimizer=optimizer,config={
        "train_micro_batch_size_per_gpu":1,"zero_optimization":{"stage":1},
        "zero_allow_untested_optimizer":True})
    orig = engine.module.transformer.wte.weight.detach().clone()
    rows = [json.loads(s) for s in Path("run/sft.jsonl").read_text().splitlines()]
    for row in rows:
        _,loss = scores(engine,pack([row],"cpu"))
        engine.backward(loss)
        engine.step()
    change = (orig-engine.module.transformer.wte.weight.detach()).abs().max().item()
    assert 0 < change < 1 and engine.global_steps==len(rows)
    print(json.dumps(dict(steps=engine.global_steps,delta=change,stage=engine.zero_optimization_stage(),device="cpu")))
    torch.distributed.destroy_process_group()
