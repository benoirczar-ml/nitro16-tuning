#!/usr/bin/env python3
# burn.py <sekundy> <fma|mem|both>  -- obciazenie GPU przez CUDA driver API + PTX (bez nvcc)
import ctypes as C, sys, time
secs=float(sys.argv[1]) if len(sys.argv)>1 else 20; mode=sys.argv[2] if len(sys.argv)>2 else "both"
cu=C.CDLL("libcuda.so.1")
def ck(r,w):
    if r: raise SystemExit(f"{w} err {r}")
PTX=b"""
.version 8.0
.target sm_89
.address_size 64
.visible .entry burn(.param .u64 out, .param .u32 iters){
 .reg .f32 a<9>; .reg .f32 k<3>; .reg .u32 r<6>; .reg .pred p; .reg .u64 d<4>;
 mov.u32 r1,%tid.x; mov.u32 r2,%ctaid.x; mov.u32 r3,%ntid.x; mad.lo.u32 r4,r2,r3,r1;
 cvt.rn.f32.u32 a1,r4; mov.f32 a2,0f3F800001; mov.f32 a3,0f3F7FFFFE; mov.f32 a4,a1; mov.f32 a5,a2; mov.f32 a6,a3; mov.f32 a7,a1; mov.f32 a8,a2;
 mov.f32 k1,0f3F7FFFFE; mov.f32 k2,0f33800000; ld.param.u32 r5,[iters]; mov.u32 r0,0;
L: fma.rn.f32 a1,a1,k1,k2; fma.rn.f32 a2,a2,k1,k2; fma.rn.f32 a3,a3,k1,k2; fma.rn.f32 a4,a4,k1,k2; fma.rn.f32 a5,a5,k1,k2; fma.rn.f32 a6,a6,k1,k2; fma.rn.f32 a7,a7,k1,k2; fma.rn.f32 a8,a8,k1,k2; fma.rn.f32 a1,a1,k1,k2; fma.rn.f32 a2,a2,k1,k2; fma.rn.f32 a3,a3,k1,k2; fma.rn.f32 a4,a4,k1,k2; fma.rn.f32 a5,a5,k1,k2; fma.rn.f32 a6,a6,k1,k2; fma.rn.f32 a7,a7,k1,k2; fma.rn.f32 a8,a8,k1,k2; 
   add.u32 r0,r0,1; setp.lt.u32 p,r0,r5; @p bra L;
 add.f32 a1,a1,a4; add.f32 a1,a1,a5; add.f32 a1,a1,a6; add.f32 a1,a1,a7; add.f32 a1,a1,a8;
 ld.param.u64 d1,[out]; cvta.to.global.u64 d1,d1; mul.wide.u32 d2,r4,4; add.u64 d3,d1,d2; st.global.f32 [d3],a1; ret; }
"""
ck(cu.cuInit(0),"init"); dev=C.c_int(); ck(cu.cuDeviceGet(C.byref(dev),0),"dev")
ctx=C.c_void_p(); ck(cu.cuCtxCreate_v2(C.byref(ctx),0,dev),"ctx")
mod=C.c_void_p(); ck(cu.cuModuleLoadData(C.byref(mod),C.c_char_p(PTX)),"ptx")
fn=C.c_void_p(); ck(cu.cuModuleGetFunction(C.byref(fn),mod,b"burn"),"fn")
blocks,threads=24*16,256; out=C.c_uint64(); ck(cu.cuMemAlloc_v2(C.byref(out),blocks*threads*4),"alloc")
MB=1024*1024; sz=1536*MB; A=C.c_uint64(); B=C.c_uint64()
if mode in("mem","both"): ck(cu.cuMemAlloc_v2(C.byref(A),sz),"A"); ck(cu.cuMemAlloc_v2(C.byref(B),sz),"B")
s1=C.c_void_p(); s2=C.c_void_p(); cu.cuStreamCreate(C.byref(s1),1); cu.cuStreamCreate(C.byref(s2),1)
it=C.c_uint32(200000); args=(C.c_void_p*2)(C.cast(C.pointer(out),C.c_void_p),C.cast(C.pointer(it),C.c_void_p))
t0=time.time(); n=0; cp=0
while time.time()-t0<secs:
    if mode in("fma","both"): ck(cu.cuLaunchKernel(fn,blocks,1,1,threads,1,1,0,s1,args,None),"launch")
    if mode in("mem","both"):
        for _ in range(4): cu.cuMemcpyDtoDAsync_v2(B,A,sz,s2); cp+=1
    cu.cuStreamSynchronize(s1); cu.cuStreamSynchronize(s2); n+=1
dt=time.time()-t0
fl=n*blocks*threads*200000*16*2/dt/1e12 if mode!="mem" else 0
bw=cp*sz*2/dt/1e9
print(f"mode={mode} t={dt:.1f}s FP32={fl:.2f} TFLOPS  memcpy_bw={bw:.0f} GB/s")
