"""Static validation only. No container daemon or cluster is required."""
from pathlib import Path
import yaml
import kubernetes_validate
from dockerfile_parse import DockerfileParser

manifest = yaml.safe_load(Path("lab/k8s.yaml").read_text())
version = kubernetes_validate.validate(manifest,"1.32.0",strict=True)
container = manifest["spec"]["template"]["spec"]["containers"][0]
assert container["resources"]["limits"]["nvidia.com/gpu"]==1
assert container["command"][2]=="lab.train"
parser = DockerfileParser(path="lab")
instructions = parser.structure
assert [r["instruction"] for r in instructions if r["instruction"]!="COMMENT"]==["ARG","FROM","WORKDIR","COPY","COPY","RUN","CMD"]
for r in instructions:
    if r["instruction"]=="COPY":
        assert all(Path(name).exists() for name in r["value"].split()[:-1])
print("Kubernetes Job schema",version,"and Dockerfile structure passed")
