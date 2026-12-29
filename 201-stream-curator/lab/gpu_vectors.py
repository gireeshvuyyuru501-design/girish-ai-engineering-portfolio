import numpy as np
from lab.features import density,neighbors

rng = np.random.default_rng(7)
centers = rng.normal(size=(8,32))
x = np.ascontiguousarray(centers.repeat(128,axis=0)+rng.normal(scale=.02,size=(1024,32)),dtype=np.float32)
x /= np.linalg.norm(x,axis=1,keepdims=True)
pairs = neighbors(x,True)
labels = density(x,True)
assert len(labels)==1024 and len(pairs)>=512
assert np.mean([i//128==j//128 for i,j,s in pairs])>.95
print("CAGRA pairs",len(pairs),"density groups",len(set(labels)-{-1}))
