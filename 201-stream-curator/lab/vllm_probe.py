"""Optional serving smoke test for a vLLM build supporting GPT2LMHeadModel."""
from pathlib import Path
import json
from vllm import LLM, SamplingParams

engine = LLM(model=str(Path("run/model").resolve()),skip_tokenizer_init=True,
             max_model_len=128,enforce_eager=True,dtype="float16")
rows = [json.loads(s) for s in Path("run/heldout.jsonl").read_text().splitlines()]
requests = [{"prompt_token_ids":list(r["instruction"].encode()[:76])+[257]} for r in rows]
results = engine.generate(requests,SamplingParams(temperature=0,max_tokens=48,
                          stop_token_ids=[256,257,258],detokenize=False))
print("requests",len(results),"tokens",sum(len(x.outputs[0].token_ids) for x in results))
