"""Exercise the existing Parquet pipeline on a single CUDA worker."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import pandas as pd


def fixtures(folder):
    for i in range(4):
        rows = [(f"  Item   {j} " if i % 2 else f"item {j}", f"v{i}", i / 4)
                for j in range(256)]
        rows.extend([("invalid", "bad", 1.5), ("missing", None, 1.0)])
        pd.DataFrame(rows, columns=["instruction", "output", "quality"]).to_parquet(
            folder / f"part{i}.parquet", index=False)


def validate(frame):
    keys = frame.instruction.str.lower().str.split().str.join(" ")
    if (len(frame) != 256 or set(keys) != {f"item {j}" for j in range(256)}
            or frame.isna().any().any() or not frame.output.eq("v3").all()
            or not frame.quality.eq(0.75).all()):
        raise ValueError("Unexpected keys, scores or winning rows")


if __name__ == "__main__":
    script = Path(__file__).resolve().parents[1] / "parquet_prepass.py"
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "input"
        source.mkdir()
        fixtures(source)
        dest = Path(tmp) / "output"
        device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        subprocess.run([sys.executable, str(script), str(source), str(dest)],
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
                       check=True, timeout=300)
        validate(pd.read_parquet(dest))
        print("PASS: single-GPU Dask-cuDF prepass, 1,032 rows -> 256 verified winners")
