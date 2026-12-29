"""Optional torchrun multi-GPU tuning on the selected SFT rows."""
import os
import json
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import GPT2LMHeadModel
from lab.train import pack, scores

def main():
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    try:
        rows = [json.loads(l) for l in Path("run/sft.jsonl").read_text().splitlines()]
        world,rank = dist.get_world_size(), dist.get_rank()
        if len(rows)%world or world < 2:
            raise ValueError("choose a worker count dividing 48, at least 2")
        model = GPT2LMHeadModel.from_pretrained("run/model",local_files_only=True).cuda().train()
        ddp = DistributedDataParallel(model,device_ids=[local])
        opt = torch.optim.AdamW(ddp.parameters(),lr=1e-5)
        for r in rows[rank::world]:
            opt.zero_grad()
            _,loss = scores(ddp, pack([r],"cuda"))
            loss.backward()
            opt.step()
        dist.barrier()
        if rank==0:
            model.save_pretrained("run/nccl")
    finally:
        dist.destroy_process_group()

if __name__=="__main__":
    main()
