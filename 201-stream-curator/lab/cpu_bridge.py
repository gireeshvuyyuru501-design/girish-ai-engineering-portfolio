"""Verify CPU DLPack aliasing and learn a scalar regressor on the SFT examples."""
import sys
import json
from pathlib import Path
import torch
import numpy as np
from lab.tabular import features
import re

def data(name):
    rows = [json.loads(s) for s in Path("run/"+name+".jsonl").read_text().splitlines()]
    return torch.tensor([[features(r["instruction"])[1]/50,1.,int(re.search(r": (\d+) normal",r["output"])[1])/50] for r in rows],dtype=torch.float32)

def fit(name):
    x = data("sft")
    test = data("heldout")
    if name=="tensorflow":
        import tensorflow as tf
        tf.config.set_visible_devices([],"GPU")
        a = tf.experimental.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(x))
        back = torch.from_dlpack(tf.experimental.dlpack.to_dlpack(a))
        weights = tf.Variable(tf.zeros((2,1)))
        @tf.function
        def update():
            with tf.GradientTape() as tape:
                loss = tf.reduce_mean((a[:,:2]@weights-a[:,2:])**2)
            weights.assign_sub(.3*tape.gradient(loss,weights))
        for _ in range(500):
            update()
        w = weights.numpy()
        version = tf.__version__
    elif name=="jax":
        import jax
        import jax.numpy as jnp
        a = jax.dlpack.from_dlpack(x,copy=False)
        back = torch.from_dlpack(a)
        @jax.jit
        def update(w):
            return w-.3*jax.grad(lambda m:jnp.mean((a[:,:2]@m-a[:,2:])**2))(w)
        w = jnp.zeros((2,1))
        for _ in range(500):
            w = update(w)
        w = np.asarray(w)
        version = jax.__version__
    else:
        raise ValueError("tensorflow or jax")
    assert x.data_ptr()==back.data_ptr()
    pred = (test[:,:2].numpy()@w)*50
    error = np.abs(pred-test[:,2:].numpy()*50)
    assert error.max()<.5
    print(json.dumps(dict(framework=name,version=version,device="cpu",shared_pointer=True,
                          max_count_error=float(error.max()),rounded_correct=int((error<.5).sum()),rows=len(test))))
if __name__=="__main__":
    fit(sys.argv[1])
