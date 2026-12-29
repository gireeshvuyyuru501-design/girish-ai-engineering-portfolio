"""Single-process sharding parity on an actual attention projection."""
import torch
from transformers import GPT2LMHeadModel
from megatron.core.tensor_parallel.utils import split_tensor_along_last_dim
from megatron.core.transformer.transformer_config import TransformerConfig

torch.set_num_threads(1)
torch.manual_seed(17)
model = GPT2LMHeadModel.from_pretrained("run/model",local_files_only=True).eval()
projection = model.transformer.h[0].attn.c_attn
x = torch.randn(2,16,model.config.n_embd)
with torch.no_grad():
    ref = projection(x)
    for n in (2,4):
        cfg = TransformerConfig(num_layers=2,hidden_size=48,num_attention_heads=4,tensor_model_parallel_size=n)
        weights = split_tensor_along_last_dim(projection.weight,cfg.tensor_model_parallel_size,True)
        biases = split_tensor_along_last_dim(projection.bias,n,True)
        combined = torch.cat([x @ weight + bias for weight,bias in zip(weights,biases)],dim=-1)
        torch.testing.assert_close(combined,ref)
        print(n,"CPU shards, max abs error",float((combined-ref).abs().max()))
