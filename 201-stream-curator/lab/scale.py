"""One row per vector, input columns f0..f11 in Parquet."""
import argparse

def main():
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("dest")
    p.add_argument("--scheduler")
    p.add_argument("--ucx",action="store_true")
    a = p.parse_args()
    from distributed import Client, wait
    from dask_cuda import LocalCUDACluster
    import dask_cudf
    from cuml.dask.cluster import KMeans
    cluster = None
    if not a.scheduler:
        cluster = LocalCUDACluster(protocol="ucx" if a.ucx else "tcp",
                                   enable_tcp_over_ucx=a.ucx, enable_nvlink=False)
    try:
        with Client(a.scheduler or cluster) as client:
            client.wait_for_workers(2,timeout=60)
            vectors = dask_cudf.read_parquet(a.source,columns=[f"f{i}" for i in range(12)])
            vectors = vectors.astype("float32").persist()
            wait(vectors)
            km = KMeans(client=client,n_clusters=6,random_state=7)
            km.fit(vectors)
            labels = km.predict(vectors)
            labels.to_frame(name="cluster").to_parquet(a.dest,write_index=False)
    finally:
        if cluster is not None:
            cluster.close()

if __name__=="__main__":
    main()
