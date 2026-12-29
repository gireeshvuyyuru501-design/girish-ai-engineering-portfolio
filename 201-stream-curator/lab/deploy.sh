#!/usr/bin/env bash
set -euo pipefail
python - <<'PY'
import json
from pathlib import Path
quality = json.loads(Path("run/quality.json").read_text())
if not quality["can_promote"] or quality["total"]!=24 or quality["exact"]!=24:
    raise SystemExit("Release blocked by exact-match quality gate")
PY
trtexec --onnx=run/repository/curator/1/model.onnx --saveEngine=run/curator.plan
tritonserver --model-repository="$PWD/run/repository" --http-address=127.0.0.1 --allow-grpc=false --allow-metrics=false
