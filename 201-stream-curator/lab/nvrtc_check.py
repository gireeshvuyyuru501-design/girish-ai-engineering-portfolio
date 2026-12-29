"""Compile the exact CuPy kernel source to PTX without loading a CUDA driver."""
import ast
import ctypes as ct
from pathlib import Path
from importlib.util import find_spec

folder = Path(next(iter(find_spec("nvidia.cuda_nvrtc").submodule_search_locations)))
lib = ct.CDLL(str(folder/"lib/libnvrtc.so.12"))
tree = ast.parse(Path("verify_cuda.py").read_text())
source = next(n.args[0].value for n in ast.walk(tree) if isinstance(n,ast.Call)
              and getattr(n.func,"attr","")=="RawKernel")
for arch in ("compute_80","compute_90"):
    handle = ct.c_void_p()
    def check(code):
        if code:
            raise RuntimeError("NVRTC status "+str(code))
    check(lib.nvrtcCreateProgram(ct.byref(handle),source.encode(),b"norms.cu",0,None,None))
    try:
        flags = (ct.c_char_p*1)(("--gpu-architecture="+arch).encode())
        status = lib.nvrtcCompileProgram(handle,1,flags)
        size = ct.c_size_t()
        if status:
            check(lib.nvrtcGetProgramLogSize(handle,ct.byref(size)))
            buf = ct.create_string_buffer(size.value)
            check(lib.nvrtcGetProgramLog(handle,buf))
            raise RuntimeError(buf.value.decode())
        check(lib.nvrtcGetPTXSize(handle,ct.byref(size)))
        buf = ct.create_string_buffer(size.value)
        check(lib.nvrtcGetPTX(handle,buf))
        assert b".entry norms(" in buf.value
        Path("run").mkdir(exist_ok=True)
        Path("run/norms_"+arch+".ptx").write_bytes(buf.value)
        print(arch,len(buf.value),"PTX bytes, norms entry present")
    finally:
        check(lib.nvrtcDestroyProgram(ct.byref(handle)))
