import numpy as np
import pyximport
pyximport.install(language_level=3)
from lab.fast import pair_scores

x = np.random.default_rng(7).normal(size=(32,12)).astype("float32")
idx = np.array([[0,1],[31,31],[14,8]],dtype="int64")
np.testing.assert_allclose(pair_scores(x,idx),[x[i]@x[j] for i,j in idx],rtol=1e-5,atol=1e-6)
try:
    pair_scores(x,np.array([[-1,0]],dtype="int64"))
except IndexError:
    print("Cython scores and bounds verified")
else:
    raise AssertionError("negative index accepted")
