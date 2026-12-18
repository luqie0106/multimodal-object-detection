"""Offline NVRTC cubin build, CUDA driver/runtime and Torch are not imported."""
import ctypes as C, hashlib, json, os, pathlib, re, sys, time
D=pathlib.Path(__file__).resolve().parent
ARCH='sm_120'
PIN='57c4e25e06e2d4f8a9357c84bcd24089a284dc88'
EXPECTED={
 'LICENSE':'866d999d3ca92d2c5dc9b0afc941c5fac6529e2d180fc638274f91f7fce161d7',
 'common_cuda_helper.hpp':'2851c7a7580a2bb1cd61d3275ab79e323364c82122781dbc217adcf8d18a5fec',
 'ms_deform_attn_cuda.cu':'5cb973adf1326bbe9852a0d60b389abcc22d1a601a45f4fbe78835a431179729',
 'ms_deform_attn_cuda_kernel.cuh':'4ca3b6d22e90ad9d11ebddff8c9f0ea76af9582fdc99066ac87847ea77e2f90a',
}
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def save(p,b):
    p=pathlib.Path(p);q=p.with_name(p.name+'.tmp');q.write_bytes(b);q.replace(p)
def compile_file(libpath):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'build must hide all devices'
    assert 'torch' not in sys.modules
    t=time.monotonic()
    for n,h in EXPECTED.items():assert sha(D/'vendor'/n)==h,(n,'untrusted upstream')
    d=(D/'vendor'/'common_cuda_helper.hpp').read_text()
    # Extract the only device macro the official MSDA header uses. The
    # PyTorch helper's atomics/includes are unnecessary for float atomicAdd.
    loop=re.search(r'^#define CUDA_1D_KERNEL_LOOP.*?(?=^#define CUDA_2D_KERNEL_LOOP)',d,re.M|re.S).group(0)
    assert len(loop.splitlines())==4 and 'gridDim.x' in loop
    names=[b'ms_deform_attn_cuda_kernel.cuh',b'common_cuda_helper.hpp',b'pytorch_cuda_helper.hpp']
    headers=[(D/'vendor'/names[0].decode()).read_bytes(),loop.encode(),
             b'// Only CUDA float atomicAdd is used in this specialization.\n']
    src=b'using int64_t = long long;\n#include "ms_deform_attn_cuda_kernel.cuh"\n'
    fwd=b'&ms_deformable_im2col_gpu_kernel<float>'
    bwd=b'&ms_deformable_col2im_gpu_kernel_shm_blocksize_aware_reduce_v1<float,32>'
    assert pathlib.Path(libpath).is_file()
    rt=C.CDLL(str(libpath))
    rt.nvrtcGetErrorString.argtypes=[C.c_int];rt.nvrtcGetErrorString.restype=C.c_char_p
    def call(fn,*a):
        rc=getattr(rt,fn)(*a)
        if rc:raise RuntimeError((fn,rc,rt.nvrtcGetErrorString(rc).decode()))
    from ctypes import c_int as I,c_void_p as P,c_char_p as S,c_size_t as Z,byref
    def bind(name,*args):
        f=getattr(rt,name); f.argtypes=list(args); f.restype=I
    bind('nvrtcVersion',C.POINTER(I),C.POINTER(I))
    bind('nvrtcCreateProgram',C.POINTER(P),S,S,I,C.POINTER(S),C.POINTER(S))
    bind('nvrtcAddNameExpression',P,S)
    bind('nvrtcCompileProgram',P,I,C.POINTER(S))
    bind('nvrtcGetProgramLogSize',P,C.POINTER(Z));bind('nvrtcGetProgramLog',P,P)
    bind('nvrtcGetLoweredName',P,S,C.POINTER(S))
    bind('nvrtcGetCUBINSize',P,C.POINTER(Z));bind('nvrtcGetCUBIN',P,P)
    bind('nvrtcDestroyProgram',C.POINTER(P))
    ma,mi=I(),I();call('nvrtcVersion',byref(ma),byref(mi))
    assert (ma.value,mi.value)==(12,8),(ma.value,mi.value)
    p=P()
    call('nvrtcCreateProgram',byref(p),src,b'codino_msda_fp32.cu',3,(S*3)(*headers),(S*3)(*names))
    opts=(b'--gpu-architecture=sm_120',b'--std=c++17')
    try:
        for e in (fwd,bwd):call('nvrtcAddNameExpression',p,e)
        rc=rt.nvrtcCompileProgram(p,len(opts),(S*len(opts))(*opts))
        logn=Z();call('nvrtcGetProgramLogSize',p,byref(logn));log=C.create_string_buffer(logn.value)
        call('nvrtcGetProgramLog',p,log)
        save(D/'native-build.log',log.value)
        if rc:raise RuntimeError(('nvrtcCompileProgram',rc,rt.nvrtcGetErrorString(rc).decode(),log.value.decode()))
        k={}
        for label,e in [('forward',fwd),('backward_c32',bwd)]:
            text=S();call('nvrtcGetLoweredName',p,e,byref(text));k[label]=text.value.decode()
        size=Z();call('nvrtcGetCUBINSize',p,byref(size));assert size.value>1024
        buf=C.create_string_buffer(size.value);call('nvrtcGetCUBIN',p,buf)
        assert bytes(buf)[:4]==b'\x7fELF'
        assert int.from_bytes(bytes(buf)[18:20],'little')==190,'not a CUDA ELF'
        pth=D/'msda-sm120.cubin';save(pth,bytes(buf))
    finally:
        call('nvrtcDestroyProgram',byref(p))
    # Proof the offline compiler did not load a CUDA driver or runtime.
    maps=pathlib.Path('/proc/self/maps').read_text().splitlines()
    cuda_runtime_seen=any('/libcuda.so' in s or '/libcudart.so' in s for s in maps)
    assert not cuda_runtime_seen
    r=dict(status='BUILT_OFFLINE_NOT_CUDA_TESTED',official_mmcv_commit=PIN,vendor_sha256=EXPECTED,
           nvrtc=[ma.value,mi.value],nvrtc_lib_sha256=sha(libpath),
           nvrtc_builtins_sha256={x.name:sha(x) for x in pathlib.Path(libpath).parent.glob('libnvrtc-builtins.so*') if x.is_file()},
           architecture=ARCH,kernels=k,options=[o.decode() for o in opts],cubin_bytes=pth.stat().st_size,
           cubin_sha256=sha(pth),cuda_driver_or_runtime_loaded=cuda_runtime_seen,cuda_executed=False,
           torch_abi_target='2.7.1+cu128, CXX11 ABI (Tensor integration uses PyTorch, driver launch ABI only)',
           compiler_cpu_wall_s=time.monotonic()-t)
    save(D/'native-build.json',(json.dumps(r,indent=2)+'\n').encode())
    print(json.dumps(r,indent=2))
if __name__=='__main__':
    assert len(sys.argv)==2
    compile_file(pathlib.Path(sys.argv[1]))
