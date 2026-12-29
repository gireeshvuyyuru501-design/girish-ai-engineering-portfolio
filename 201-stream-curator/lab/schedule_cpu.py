"""Test the DeepSpeed optimizer scheduler without distributed communication."""
import json
from pathlib import Path
from deepspeed.runtime.lr_schedules import WarmupDecayLR
import torch
from transformers import GPT2LMHeadModel
from lab.train import pack, scores

torch.set_num_threads(1)
model = GPT2LMHeadModel.from_pretrained("run/model",local_files_only=True).train()
rows = [json.loads(s) for s in Path("run/sft.jsonl").read_text().splitlines()]
opt = torch.optim.AdamW(model.parameters(),lr=1e-5)
lr = WarmupDecayLR(opt,total_num_steps=len(rows),warmup_num_steps=6,warmup_max_lr=1e-5,warmup_type="linear")
before = model.transformer.wte.weight.detach().clone()
for step,row in enumerate(rows):
    opt.zero_grad()
    lr.step(step)
    _,loss = scores(model,pack([row],"cpu"))
    loss.backward()
    opt.step()
delta = float((model.transformer.wte.weight.detach()-before).abs().max())
assert 0 < delta < 1
print(json.dumps(dict(steps=len(rows),max_update=delta,scheduler="DeepSpeed WarmupDecayLR",device="cpu")))
