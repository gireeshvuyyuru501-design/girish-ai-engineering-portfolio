"""CUDA array handoffs and optional cross-framework checks."""
import argparse
import cupy as cp
import torch

def verify(framework):
    a = cp.arange(128*12,dtype=cp.float32).reshape(128,12)
    cp.cuda.get_current_stream().synchronize()
    ptr = a.__cuda_array_interface__["data"][0]
    view = torch.as_tensor(a, device="cuda")
    via_dlpack = torch.from_dlpack(a)
    assert ptr == view.data_ptr() == via_dlpack.data_ptr()
    torch.testing.assert_close(view,via_dlpack)
    if framework=="jax":
        import jax.dlpack
        result = jax.dlpack.from_dlpack(a,copy=False)
        assert result.unsafe_buffer_pointer()==ptr
    if framework=="tensorflow":
        import tensorflow as tf
        for device in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(device,True)
        result = tf.experimental.dlpack.from_dlpack(a.__dlpack__())
        assert float(tf.reduce_sum(result).numpy())==float(a.sum())
    print("handoff passed:",framework)

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--framework",choices=["torch","jax","tensorflow"],default="torch")
    verify(p.parse_args().framework)
