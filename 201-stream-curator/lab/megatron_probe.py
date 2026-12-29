"""Optional Megatron Core tensor-parallel projection smoke test."""
import os
import torch
import torch.distributed as dist
from megatron.core import parallel_state as ps
from megatron.core.tensor_parallel.layers import ColumnParallelLinear
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
try:
    tp = dist.get_world_size()
    if tp not in (2,4):
        raise ValueError("use two or four GPUs")
    ps.initialize_model_parallel(tensor_model_parallel_size=tp)
    model_parallel_cuda_manual_seed(42)
    cfg = TransformerConfig(num_layers=2,hidden_size=48,num_attention_heads=4,
                            tensor_model_parallel_size=tp,use_cpu_initialization=True)
    layer = ColumnParallelLinear(48,96,config=cfg,init_method=torch.nn.init.xavier_uniform_,
                                 gather_output=True,bias=False).cuda()
    out,_ = layer(torch.ones(8,1,48,device="cuda"))
    assert tuple(out.shape)==(8,1,96) and torch.isfinite(out).all()
    print("rank",dist.get_rank(),"projection",out.shape)
finally:
    ps.destroy_model_parallel()
    dist.destroy_process_group()
