# Execution report · December 29, 2026

All commands run from 201-stream-curator. CPU tests used Python 3.12 and PyTorch 2.6.0+cpu. Use separate environments for optional integrations to avoid replacing compatible accelerator dependencies. Obtain the trained artifacts by running lab/run.sh or using the included ZIP. The main release gate remains closed. The Transformer matched 0 of 24 exact answers.

| Run | Observed result | Boundary |
|---|---|---|
| Eight pairs, rule-based | Six training pairs, two validation pairs. The reranker preferred the rule choice in both validation examples. | No human labels. Tiny style experiment only. |
| TensorFlow CPU 2.20.0 and JAX 0.7.2 | Both round trips shared PyTorch's DLPack pointer. Both regressors rounded 24/24 counts correctly. | Same synthetic two-exception template, not text generation or CUDA. |
| DeepSpeed 0.16.9 | 48 CPU optimizer steps with WarmupDecayLR. Maximum embedding change 0.000241194. | ZeRO-1 Gloo failed with operation not permitted. |
| Megatron Core 0.12.1 | CPU projection split into two and four shards. Maximum absolute difference 0 for both. | Single process. No NCCL or distributed performance result. |
| Ray 2.49.2 | Ray Train local checkpoint loaded. ONNX matched all 24 previously saved predictions. | Raylet startup denied a system operation. Worker evaluation timed out. Reproducibility does not imply correct answers. |
| CUDA C++ NVRTC 12.6.85 | Compiled the actual norms kernel for compute_80 and compute_90, 2152 PTX bytes each. | Compiled only. No kernel launch. |
| Docker and Kubernetes | Parsed Dockerfile steps and COPY inputs. Strict Kubernetes 1.32 Job schema passed. | No Docker daemon, image build, scheduler or cluster run. |
| Triton client 2.76.0 | Parsed model config protobuf and matched ids INT32 [1,128] and logits FP32 [1,259] against ONNX. | No Triton server or TensorRT engine launched. |

## Reproduce the checks

Run the following in environments with the corresponding packages in the table. For static checks add dockerfile-parse 2.0.1 and kubernetes-validate 1.37.0. For offline PTX use nvidia-cuda-nvrtc-cu12 12.6.85 on Linux.

```bash
python -m lab.eight
python -m lab.feedback --preferences run/rules.jsonl
python -m lab.cpu_bridge tensorflow
JAX_PLATFORMS=cpu python -m lab.cpu_bridge jax
DS_ACCELERATOR=cpu python -m lab.schedule_cpu
python -m lab.megatron_cpu
python -m lab.ray_local
python -m lab.nvrtc_check
python -m lab.manifest_check
python -m lab.triton_check
```

For human feedback run **python -m lab.eight --review** locally, review each A/B pair and enter eight choices. Then run **python -m lab.feedback --preferences run/reviewer.jsonl**. The private labels and supplied-feedback weights stay under ignored run/. The frozen language model does not change. Only the two-choice policy and reward head are fitted.

## Remaining hardware verification

Run **python -m lab.gpu_verify** on an isolated compatible NVIDIA host after generating run/model and run/sft.jsonl. It writes run/gpu_checks/status.json and per-test logs. This host returned exit code 2 with zero CUDA devices. All 13 checks were blocked. Exit 1 means incomplete or failed checks with a device present. Exit 0 covers only the checks actually enumerated. Two GPU jobs write their own training artifacts. Install the dependencies in the training guide before execution.

For Dask-cuDF, UCX, multi-node features, Kubernetes and release-gated TensorRT/Triton follow [the additional run instructions](README.md). On a Gloo-capable CPU host try DS_ACCELERATOR=cpu python -m torch.distributed.run --standalone --nproc-per-node=1 -m lab.zero_cpu. For two local Ray actors run python -m lab.ray_eval.

On the original CPU host, no GPU bandwidth, transfer latency, kernel throughput, Nsight traces, production deployment or human feedback results were observed.

See the [subsequent single-T4 results](../README.md#single-gpu-colab-results) for separate Colab checks.
