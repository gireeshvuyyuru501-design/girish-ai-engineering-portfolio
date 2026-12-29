# Training and deployment lab

Run from the parent directory. The original local dashboard and SQLite curator remain available. The training service is separate so a browser refresh cannot launch an expensive job.

## Reproduce the CPU experiment

Use Linux or WSL2, Python 3.12, a fresh virtual environment and a C compiler for the optional Cython test. The first UMAP run compiles numerical routines. The compact GPT-2 architecture starts from random weights, with no downloaded model or tokenizer. CPU wheels can be installed first using the PyTorch CPU package index.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r lab/requirements.txt
python -m lab.check_fast
bash lab/run.sh
python -m lab.serve
```

From another terminal:

```bash
curl http://127.0.0.1:8791/generate -H 'Content-Type: application/json' -d '{"instruction":"Summarize solar farms with 29 records and 2 exceptions."}'
```

The response separates the raw completion from the validated answer and its source. The deterministic checker handles six templates and abstains outside its domain. The server is a local demo only. Use synthetic inputs. Keep run/ private and start from a clean directory when changing data. Never publish private training data or model artifacts.

For live ingestion, start the parent dashboard with python curator.py, run python replay.py and then run **bash lab/run.sh --database stream.db**. This takes a read-only snapshot of up to 240 distinct rows. Use 104 or more unique prompts in the same short English demo format. Database mode expects the default synthetic answer format for preference construction. For other tasks supply your own pairs and replace the template evaluator before interpreting results.

## Data and evaluation

- The demo replays 300 examples through the same Curator class as the HTTP service. SQLite collapses normalized prompt keys. PCA and K-Means run over character features. Every unique example fits the 256-record budget. Sorting by prompt before shuffling removes dependence on the ordering of these first clusters.
- Set aside 24 prompts before fitting TF-IDF, UMAP and HDBSCAN. Rank by caller quality, take one per non-noise group then fill to 48. The candidate audit checks a nearest neighbor per row and only suppresses a pair with cosine score at least 0.995 and identical answers. This is conservative, not exhaustive. Use --encoder /local/model with sentence-transformers installed for dense semantic embeddings. GPU mode uses cuVS CAGRA instead of exact CPU neighbor discovery.
- Tokens are bytes, with padding 256, separator 257 and end 258. Inputs truncate to 76 prompt and 48 answer bytes. Pretraining predicts both sequences. SFT masks prompt loss. DPO compares paired completions against the frozen SFT reference. The synthetic negative changes the exception count. Validation NLL is answer loss per unmasked token. The lowest validation NLL selects the checkpoint. These same 24 prompts are reused for model selection and evaluation, so the result is not an independent generalization estimate.
- lab.feedback learns a pairwise reward and trains a two-choice REINFORCE reranker on frozen representations. The generator weights remain unchanged in this step. The default uses synthetic preferences. For a human-feedback experiment run python -m lab.feedback --preferences local_pairs.jsonl with at least eight reviewed records containing instruction, chosen and rejected from run/sft.jsonl prompts. For DPO use python -m lab.train --preferences local_pairs.jsonl with the same seed and data. The feedback stage in run.sh always uses synthetic negatives. No human study or PPO training has been performed.
- Export is fixed to [1,128] int32 token IDs. The model predicts [1,259] logits. ONNX parity tests one next-token vector per validation prompt. Autoregressive exact match measures complete answers separately. Use bash lab/deploy.sh only after a fresh evaluation. It blocks deployment unless all 24 raw answers match. TensorRT conversion is a separate engine build. The Triton configuration serves ONNX, not the TensorRT plan.

## Hardware checks and reproduction commands

See the [single-T4 results](../README.md#single-gpu-colab-results) for completed checks. The table also lists optional tests that require additional hardware or services.

Install compatible versions in isolated environments. The CPU requirements do not install GPU libraries. Select a RAPIDS environment including cuDF, cuML, cuVS, Dask-CUDA, CuPy, CUDA PyTorch and matching drivers. Add the training dependencies without replacing compatible RAPIDS pins.

| Skill | Entry point | What to verify |
|---|---|---|
| RAPIDS and cuVS | bash lab/run.sh --gpu | GPU deduplication, PCA, K-Means, UMAP, HDBSCAN, CAGRA, PyTorch training. Small demo only. |
| DLPack, CUDA Array Interface | python -m lab.interop | CuPy and Torch pointer equality. Optional --framework jax or --framework tensorflow in compatible environments. Only selected buffers are shared. |
| CUDA C++ and Cython | python verify_cuda.py and python -m lab.check_fast | Compare custom row norms and checked vector pair scores with references. Independent diagnostics. |
| Nsight Systems and Compute | bash lab/profile.sh | Inspect H2D and D2D event timings, memory throughput, transfer stalls, kernel duration, occupancy and warp stalls. Requires NVIDIA profiling permissions. |
| Dask-cuDF, UCX | python distributed.py input.parquet output-dir, then separately python -m lab.scale vectors.parquet labels-dir --ucx | Supply float features f0 through f11 in partitioned Parquet for distributed cuML K-Means. Requires at least two workers and UCX support. For multi-node use --scheduler with an existing trusted Dask scheduler. |
| NCCL and PyTorch | torchrun --standalone --nproc-per-node=2 -m lab.nccl_train | Additional DDP tuning, one GPU per rank. Use shared run/ storage across nodes. |
| DeepSpeed | deepspeed --num_gpus 2 --module lab.deepspeed_sft | Additional ZeRO stage 1 tuning. |
| Megatron-LM | torchrun --standalone --nproc-per-node=2 -m lab.megatron_probe | Megatron Core tensor-parallel projection only. |
| Ray | python -m lab.ray_eval | Two local CPU evaluation actors. |
| Kubernetes | docker build --build-arg BASE=YOUR_COMPATIBLE_GPU_IMAGE -f lab/Dockerfile -t stream-curator:local . | Review lab/k8s.yaml. Preload the image on a GPU node, provision the named volume and install NVIDIA device support before applying. |
| vLLM | python -m lab.vllm_probe | Requires GPT2LMHeadModel support. Uses token IDs directly. |
| TensorRT and Triton Inference Server | bash lab/deploy.sh | Requires trtexec and tritonserver. Never bypass a failed release gate. |

cuVS is the target for approximate vector search. There is no direct RAFT modification, upstream open-source contribution, production migration, multi-node benchmark or terabyte-scale claim. No GPU acceleration factor has been measured.
