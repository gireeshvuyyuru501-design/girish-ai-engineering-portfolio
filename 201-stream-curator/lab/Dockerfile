# Supply a compatible NVIDIA RAPIDS image with PyTorch and cuVS already installed.
ARG BASE
FROM ${BASE}
WORKDIR /app
COPY curator.py replay.py index.html ./
COPY lab/ lab/
RUN python -m pip install transformers==4.48.3 scikit-learn && python -c "import torch,cuml,cudf,cuvs,cupy"
CMD ["python","-m","lab.train","--gpu","--steps","240"]
