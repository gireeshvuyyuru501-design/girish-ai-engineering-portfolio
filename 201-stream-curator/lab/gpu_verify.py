"""Run independent NVIDIA diagnostics. Never invent measurements for missing hardware."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import torch

root = Path("run/gpu_checks")
root.mkdir(exist_ok=True,parents=True)
count = torch.cuda.device_count()
report = dict(torch=str(torch.__version__),cuda=torch.version.cuda,
              devices=[torch.cuda.get_device_name(i) for i in range(count)],checks={})
py = sys.executable
def check(name,args,needed=1,env=None):
    result = report["checks"][name] = {}
    if count < needed:
        result.update(status="blocked",reason=f"needs {needed} CUDA devices")
    elif not shutil.which(args[0]):
        result.update(status="blocked",reason="missing "+args[0])
    else:
        try:
            with (root/(name+".log")).open("w") as stream:
                action = subprocess.run(args,env={**os.environ,**(env or {})},stdout=stream,
                                        stderr=subprocess.STDOUT,timeout=600)
            result.update(status="passed" if action.returncode==0 else "failed",exit=action.returncode)
        except subprocess.TimeoutExpired:
            result.update(status="timeout")
    (root/"status.json").write_text(json.dumps(report,indent=2))
    print(name,result["status"],flush=True)

check("cudf_cuml",[py,"-m","unittest","test_curator.Tests.test_gpu"],env={"TEST_GPU":"1"})
check("cagra_umap",[py,"-m","lab.gpu_vectors"])
check("cuda_kernel",[py,"verify_cuda.py"])
for f in ("torch","jax","tensorflow"):
    check(f+"_bridge",[py,"-m","lab.interop","--framework",f])
check("bandwidth",[py,"-m","lab.gpu_bench"])
check("nsys",["nsys","profile","--force-overwrite=true","--trace=cuda,nvtx,osrt","-o",str(root/"transfer"),py,"-m","lab.gpu_bench"])
check("ncu",["ncu","--force-overwrite","--set","full","--kernel-name","regex:norms","-o",str(root/"kernel"),py,"verify_cuda.py"])
check("nccl", [py,"-m","torch.distributed.run","--standalone","--nproc-per-node=2","-m","lab.nccl_train"],2)
check("megatron", [py,"-m","torch.distributed.run","--standalone","--nproc-per-node=2","-m","lab.megatron_probe"],2)
check("deepspeed",["deepspeed","--num_gpus","2","--module","lab.deepspeed_sft"],2)
check("vllm",[py,"-m","lab.vllm_probe"])
if not count:
    sys.exit(2)
sys.exit(int(any(r["status"]!="passed" for r in report["checks"].values())))
