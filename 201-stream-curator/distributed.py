"""Optional offline multi-GPU prepass for large Parquet collections."""
import argparse

if __name__ == "__main__":
    from dask_cuda import LocalCUDACluster
    from distributed import Client
    import dask_cudf
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("destination")
    args = p.parse_args()
    with LocalCUDACluster() as cluster, Client(cluster) as client:
        frame = dask_cudf.read_parquet(args.source,columns=["instruction","output","quality"])
        frame = frame.dropna()
        frame = frame[(frame.quality >= 0) & (frame.quality <= 1)]
        frame["key"] = frame.instruction.str.lower().str.strip().str.replace(r"\s+", " ", regex=True)
        best = frame.groupby("key").quality.max().reset_index()
        winners = frame.merge(best,on=["key","quality"]).drop_duplicates(subset=["key"])
        winners[["instruction","output","quality"]].to_parquet(args.destination,write_index=False)
