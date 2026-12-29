"""Compare the Triton model config protobuf against the actual ONNX graph."""
from importlib.metadata import distribution
import runpy
from pathlib import Path
import onnx
from google.protobuf import text_format

# Only the generated protobuf schema is needed for offline validation.
schema = distribution("tritonclient").locate_file("tritonclient/grpc/model_config_pb2.py")
pb = runpy.run_path(str(schema))
root = Path("run/repository/curator")
config = text_format.Parse((root/"config.pbtxt").read_text(),pb["ModelConfig"]())
graph = onnx.load(root/"1/model.onnx").graph
assert config.platform=="onnxruntime_onnx" and config.name==root.name and config.max_batch_size==0
types = {onnx.TensorProto.INT32:pb["TYPE_INT32"],onnx.TensorProto.FLOAT:pb["TYPE_FP32"]}
for declarations, actual in [(config.input,graph.input),(config.output,graph.output)]:
    assert len(declarations)==len(actual)==1
    for decl,item in zip(declarations,actual):
        tensor = item.type.tensor_type
        assert decl.name==item.name and types[tensor.elem_type]==decl.data_type
        assert list(decl.dims)==[d.dim_value for d in tensor.shape.dim]
        print(item.name,list(decl.dims),onnx.TensorProto.DataType.Name(tensor.elem_type))
