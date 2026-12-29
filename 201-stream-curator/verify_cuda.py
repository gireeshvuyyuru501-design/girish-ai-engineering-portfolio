"""Optional diagnostic. Compare a CUDA C++ row norm kernel to PyTorch."""
import cupy as cp
import torch

norms = cp.RawKernel(r"""
extern "C" __global__ void norms(const float* x, float* y, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float sum = 0;
    for (int j = 0; j < cols; ++j) {
        float a = x[i * cols + j];
        sum = fmaf(a, a, sum);
    }
    y[i] = sqrtf(sum);
}
""", "norms")
for n in (1, 127, 128, 129, 2048):
    x = cp.random.standard_normal((n, 12), dtype=cp.float32)
    y = cp.empty(n, dtype=cp.float32)
    norms(((n+127)//128,), (128,), (x,y,cp.int32(n),cp.int32(12)))
    torch.testing.assert_close(torch.from_dlpack(y),torch.from_dlpack(x).norm(dim=1))
print("CUDA norm checks passed")
