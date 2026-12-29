# Stream Curator | Live instruction sampling

**Author** [Girish Vuyyuru](https://github.com/gireeshvuyyuru501-design) · Project 201 · [MIT License](LICENSE)

Stream Curator accepts instruction examples over HTTP, removes duplicates and selects training samples across clusters. The training lab compares checkpoints and checks whether the model can generate correct answers before deployment.

[Live dashboard screenshot](dashboard.png) · [Evaluation dashboard](lab/results/comparison.png) · [T4 benchmarks](#single-gpu-colab-results) · [Post-training checks](#post-training-checks-on-the-t4-run)

## Tools and measured results

| Task | Tools | Result |
| --- | --- | --- |
| Live sampling | Python, SQLite, scikit-learn | 300 synthetic records yielded 240 unique prompts and 12 selections |
| GPU curation | NVIDIA RAPIDS, cuDF, cuML, Dask-CUDA, Dask-cuDF | One Tesla T4 retained 256 highest-quality records from 1,032 rows in a separate Parquet test |
| Vector search and clustering | cuVS CAGRA, PCA, K-Means, UMAP, HDBSCAN | 873 candidate pairs in a 1,024-vector test |
| Kernel and transfer profiling | CUDA C++, CuPy, Nsight Systems, Nsight Compute | Verified row norms and measured 5.44 ms median host-to-device latency for 64 MiB |
| Tensor exchange | DLPack, CUDA Array Interface, PyTorch, JAX, TensorFlow | Verified shared pointers for PyTorch and JAX and numerical agreement for TensorFlow |
| Training | Hugging Face Transformers, PyTorch, DeepSpeed ZeRO-1 | 720 steps across three stages plus a separate 48-step single-rank run |
| Evaluation | ONNX, ONNX Runtime, Ray | Both GPU checkpoints scored 0/24 exact matches. Deployment remains blocked |

The tests used synthetic data. Multi-GPU scaling and production deployment remain unverified.

[CPU, CUDA compilation and deployment validation report](lab/VALIDATION.md)

## End-to-end training experiment

[Run the training lab](lab/README.md) · [Measured results](lab/results) · [Evaluation dashboard](lab/results/comparison.png)

The CPU lab trains a 75,216-parameter Hugging Face GPT-2 model from scratch, performs supervised fine-tuning and direct preference optimization, then exports the lowest-loss checkpoint to ONNX. It also trains a separate reward-based reranker with synthetic preferences. The original online shortlist contains 12 prompts. The offline lab uses a separate 48-example sampling budget with UMAP and HDBSCAN.

![Validation report](lab/results/comparison.png)

**Release blocked.** The raw model produced zero exact answers on 24 synthetic validation prompts. A scikit-learn regression baseline trained on 48 examples matched 17 and abstained on seven outside its training range. All prompts used two exceptions. The baseline learned a slope near one and an intercept near minus two, then rendered a fixed template. A deterministic arithmetic checker independently corrected all 24 Transformer outputs. None of those corrections count as model accuracy.

Run bash lab/run.sh from this directory after installing the lab dependencies. Open run/report.html to review the experiment. For custom inputs, replace the demo-specific reward, reporting and evaluation logic. The optional accelerator scripts are unverified on hardware.


A local microbatch service for selecting a small, diverse set of examples before supervised fine-tuning. It accepts live HTTP writes, persists the best answer per normalized prompt and serves a polling dashboard and a training JSONL export.

![Live CPU dashboard on synthetic input](dashboard.png)

## Run locally

Use Python 3.12 in a virtual environment. Run these commands from this folder.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python smoke.py
python curator.py
```

Open http://127.0.0.1:8787/ and run `python replay.py` in a second terminal. The dashboard refreshes every 1.5 seconds. Stop the server with Ctrl+C. SQLite persists across restarts. Use `python curator.py --db :memory:` for a clean replay. Stop any existing server on 8787 before running smoke.py.

### Send your own data

```sh
curl -X POST http://127.0.0.1:8787/batch -H 'Content-Type: application/json' -d '[{"instruction":"Count exceptions in A B B","output":"One A","quality":0.91}]'
curl http://127.0.0.1:8787/sft -o training.jsonl
```

POST /batch accepts 1–512 rows up to 2 MB. GET /snapshot returns sampled records with cluster and quality. GET /sft exports only instruction and output. Use synthetic or cleared data only. The service binds to localhost and has no authentication.

## Design and trade-offs

1. Validate the entire batch. Case-fold and collapse whitespace. Keep the highest supplied quality per key across batches, retaining the first answer on a tie. Quality is a caller score, not a learned reward.
2. Hash character n-grams into 512 features for the last 2,048 distinct inserts. Reduce to at most 12 principal components and cluster with up to six K-Means centers.
3. Select one top answer per cluster before choosing second-ranked answers. Break equal ranks by quality and prompt. This favors coverage and may overweight small clusters.
4. Refit on reads and writes. Cluster IDs can change between windows. A single HTTP worker serializes requests. The window bounds feature memory, while SQLite storage grows with unique keys.

## Measured CPU replay

[Benchmark JSON](benchmark.json) records one local run with Python 3.12 and scikit-learn 1.8.0. Run `python smoke.py` to repeat with an in-memory database. Twenty batches of 15 synthetic records yielded 240 distinct prompts, 60 duplicates and 12 selected examples across six clusters. Median ingest time was 20.705 ms and nearest-rank p95 was 40.15 ms. The timer includes validation, database work and selection, excluding HTTP overhead and browser refresh. This small replay does not establish production latency or GPU speedup.

## Optional NVIDIA path — single-GPU checks completed

Start in a Linux RAPIDS environment with matching CUDA driver, cuDF, cuML, CuPy, PyTorch CUDA, pandas, Dask-cuDF and Dask-CUDA. See the [RAPIDS installer](https://docs.rapids.ai/install/). Install the CPU requirements in the same compatible environment.

```sh
TEST_GPU=1 python -m unittest -v
python verify_cuda.py
python curator.py --gpu --db :memory:
# Second terminal
python replay.py --delay 0.02
```

GPU mode deduplicates within batches in cuDF and runs cuML PCA and K-Means. PyTorch consumes the projected CuPy matrix through DLPack and checks the device pointer. Only this handoff shares memory. SQLite, feature hashing, final labels and the HTTP layer use the host. GPU mode fails if required packages or devices are missing.

Optional offline prepass on a multi-GPU host with Parquet input containing the same three fields and a fresh output directory:

```sh
python parquet_prepass.py input.parquet curated_parquet
nsys profile --trace=cuda,nvtx,osrt -o pipeline env TEST_GPU=1 python -m unittest test_curator.Tests.test_gpu
ncu --kernel-name regex:norms python verify_cuda.py
```

The Dask-cuDF prepass uses lowercase normalization and arbitrary tie selection. It is independent of the online service. The CUDA C++ row-norm kernel is a standalone correctness experiment with a PyTorch reference. The original curator only prepares data. The separate training lab supports CPU and CUDA. One local GPU worker passed. Multi-GPU scaling remains untested. Compare CPU and GPU on equivalent fresh runs and examine copy costs before scaling.

## Single-GPU Colab results

On December 29, 2026, the project author ran the following checks on one Tesla T4 with PyTorch 2.14.1+cu130. These results come from the Colab console for the original benchmark and kernel scripts.

| 64 MiB copy | Median of 30 CUDA event timings | Effective throughput |
| --- | ---: | ---: |
| Pinned host to device | 5.4343 ms | 12.35 GB/s |
| Device to device | 0.5632 ms | 238.32 GB/s |

Device throughput counts both reads and writes. These microbenchmarks do not establish an end-to-end speedup. The CUDA C++ row norm passed against PyTorch for 1, 127, 128, 129 and 2,048 rows. CuPy and PyTorch shared the same GPU pointer via both DLPack and the CUDA Array Interface.

Reproduce from this directory with a CUDA-enabled PyTorch installation and CuPy.

```bash
python -m lab.gpu_bench
python verify_cuda.py
python -m lab.interop --framework torch
```

The Parquet script was renamed to avoid shadowing Dask's distributed package. Run it in a fresh Python process.

### Second T4 run on December 29, 2026

All 10 checks in the single-T4 Colab run passed at revision 496058f according to the author's console log. This is separate from the 13-check lab suite. The raw profiler files are not included here.

* The RAPIDS test passed with cuDF and cuML PCA/K-Means, checking 240 unique prompts, 12 selections and a positive mean norm.
* On 1,024 synthetic vectors, cuVS CAGRA returned 873 pairs. Over 95% matched within their source group. UMAP and HDBSCAN produced 29 non-noise groups from eight generating centers. The test checks pair agreement, not recovery of the eight centers.
* Dask-CUDA 26.06.00, distributed and Dask-cuDF imported successfully. No worker was launched by this check.
* CUDA row norms passed again. The PyTorch and JAX checks verified pointer identity. TensorFlow verified the DLPack reduction numerically.
* The unprofiled 64 MiB benchmark measured 5.443 ms (12.33 GB/s) host to device and 0.578 ms (232.12 GB/s effective) within the GPU.
* Nsight Systems generated `transfer_profile.nsys-rep`. The profiled run measured 5.451 ms and 0.599 ms respectively.

* Nsight Compute profiled the CUDA `norms` kernel in nine passes, with correctness checks passing, and generated `kernel_profile.ncu-rep`. No kernel speedup was measured.

Run `TEST_GPU=1 python -m unittest test_curator.Tests.test_gpu` and `python -m lab.gpu_vectors` for the RAPIDS and vector checks. Run `python -m lab.interop --framework jax` or substitute `tensorflow` for the other handoffs.

### Single-GPU Dask-CUDA worker test — passed

Run `python -m lab.check_dask_worker` from the project directory with pandas, PyArrow, distributed, Dask-CUDA and Dask-cuDF installed. This launches the actual Parquet prepass with one visible GPU and checks the highest-quality rows across four input files. On December 29, 2026, the Colab run at revision 48101d7 passed. A Dask-CUDA worker processed 1,032 synthetic rows (1,024 candidates plus eight invalid rows). The test verified all 256 normalized keys and confirmed that each retained row had output v3 and quality 0.75. This is a separate integration test beyond the ten checks above.

### Tesla T4 training — December 29, 2026

The Colab metrics at revision 8e6cdb0 show 240 optimizer steps per stage for a 75,216-parameter GPT-2 model. Of 300 synthetic records, 240 were unique. Training used 216 prompts, with 48 selected for SFT. The remaining 24 prompts were used for checkpoint selection.

| Stage | Validation answer negative log-likelihood (lower is better) |
| --- | ---: |
| Initial | 5.53788 |
| Pretraining | 0.13405 |
| Supervised fine-tuning | 0.13457 |
| DPO with synthetic preferences | 0.58534 |

Pretraining won by 0.00052 over SFT. DPO increased loss. These values measure token prediction on the selection split, not exact answer accuracy or independent test performance. No human preferences were used.

Run `python -m lab.train --gpu --steps 240 --out run_gpu` once. With the saved checkpoints present, run `python -m lab.check_gpu_answers` to compare raw greedy answers before any corrections. Keep the local run_gpu folder private.


### Post-training checks on the T4 run

**Deployment blocked.** Both saved CUDA checkpoints scored 0/24 raw greedy exact matches. The selected checkpoint also scored 0/24 in ONNX Runtime and in a local two-actor Ray CPU evaluation. The arithmetic validator supplied all 24 correct answers. This tests six known templates and gives no evidence of model accuracy beyond them.

The original opset 17 export failed ONNX Runtime graph validation in Colab. With opset 18 and embedded weights, the maximum absolute next-token logit difference from PyTorch was 5.36442e-6 across 24 prompts. A separate single-rank DeepSpeed ZeRO-1 run with PyTorch Adam saved global_step48. This checkpoint has not been evaluated. No multi-GPU speedup was tested.

To repeat with the saved run_gpu directory, use a fresh working directory so existing checkpoints stay intact. Install the lab dependencies plus onnxscript, Ray and DeepSpeed in a compatible CUDA environment.

```bash
export PYTHONPATH="$PWD"
work=$(mktemp -d)
cp -r run_gpu "$work/run"
cd "$work"
python -m lab.export
python -m lab.evaluate
python -m lab.report
python -m lab.ray_eval
python -m torch.distributed.run --standalone --nproc-per-node=1 --module lab.deepspeed_sft
```
