#!/usr/bin/env bash
set -euo pipefail
mkdir -p run
python -m lab.interop
python verify_cuda.py
python -m lab.gpu_bench >run/bandwidth.json
nsys profile --trace=cuda,nvtx,osrt --stats=true -o run/transfers python -m lab.gpu_bench
nsys profile --trace=cuda,nvtx,osrt --stats=true -o run/curation env TEST_GPU=1 python -m unittest test_curator.Tests.test_gpu
ncu --set full --kernel-name regex:norms -o run/norms python verify_cuda.py
