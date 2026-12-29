"""Additional tuning via DeepSpeed ZeRO stage 1. Use deepspeed --module."""
import os
import json
from pathlib import Path
import deepspeed
from transformers import GPT2LMHeadModel
from lab.train import pack, scores

if __name__=="__main__":
    world = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    config = dict(train_micro_batch_size_per_gpu=1,gradient_accumulation_steps=1,
                  optimizer=dict(type="Adam",params=dict(lr=1e-5,torch_adam=True)),zero_optimization=dict(stage=1))
    model = GPT2LMHeadModel.from_pretrained("run/model",local_files_only=True).train()
    engine,_,_,_ = deepspeed.initialize(model=model,model_parameters=model.parameters(),config=config)
    rows = [json.loads(s) for s in Path("run/sft.jsonl").read_text().splitlines()]
    if len(rows)%world:
        raise ValueError("worker count must divide selected set")
    for row in rows[rank::world]:
        _,loss = scores(engine,pack([row],engine.device))
        engine.backward(loss)
        engine.step()
    engine.save_checkpoint("run/zero")
