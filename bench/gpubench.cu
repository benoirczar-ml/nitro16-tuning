// gpubench: przepustowosc RTX 4060 Laptop w kazdej precyzji + pamiec + PCIe, z pomiarem zegara/mocy (NVML)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <nvml.h>
#include <vector>
#include <functional>
#define CK(x) do{auto e=(x); if(e){fprintf(stderr,"%s:%d err %d\n",__FILE__,__LINE__,(int)e); exit(1);} }while(0)
static nvmlDevice_t nd; static double secs=3.0;
struct R{double val, mhz, w, temp;};
// uruchamia f w petli przez ~secs, zwraca (iteracje/s), sredni zegar, moc
R run(std::function<void()> f, double work_per_iter){
  for(int i=0;i<3;i++) f(); cudaDeviceSynchronize();
  cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
  double ms=0; long it=0; double sm=0,sw=0,st=0; int ns=0;
  cudaEventRecord(a);
  while(ms<secs*1000){
    f(); f(); it+=2; cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime((float*)&ms,a,b);
    float t; cudaEventElapsedTime(&t,a,b); ms=t;
    unsigned c,p,tt; nvmlDeviceGetClockInfo(nd,NVML_CLOCK_SM,&c); nvmlDeviceGetPowerUsage(nd,&p); nvmlDeviceGetTemperature(nd,NVML_TEMPERATURE_GPU,&tt);
    sm+=c; sw+=p/1000.0; st+=tt; ns++;
  }
  return {work_per_iter*it/(ms/1000.0), sm/ns, sw/ns, st/ns};
}
__global__ void fma_k(float* out, float k1, float k2, int iters){
  float a[8]; int id=blockIdx.x*blockDim.x+threadIdx.x;
  #pragma unroll
  for(int j=0;j<8;j++) a[j]=id*0.001f+j;
  for(int i=0;i<iters;i++){
    #pragma unroll
    for(int j=0;j<8;j++) a[j]=fmaf(a[j],k1,k2);
    #pragma unroll
    for(int j=0;j<8;j++) a[j]=fmaf(a[j],k2,k1);
  }
  float s=0; for(int j=0;j<8;j++) s+=a[j]; if(s==1.2345f) out[id]=s;
}
__global__ void hfma_k(half2* out, half2 k1, half2 k2, int iters){
  half2 a[8]; int id=blockIdx.x*blockDim.x+threadIdx.x;
  for(int j=0;j<8;j++) a[j]=__floats2half2_rn(id*1e-3f,j);
  for(int i=0;i<iters;i++){
    #pragma unroll
    for(int j=0;j<8;j++) a[j]=__hfma2(a[j],k1,k2);
    #pragma unroll
    for(int j=0;j<8;j++) a[j]=__hfma2(a[j],k2,k1);
  }
  half2 s=a[0]; for(int j=1;j<8;j++) s=__hadd2(s,a[j]); if(__low2float(s)==1.2345f) out[id]=s;
}
__global__ void copy_k(const float4* __restrict__ s, float4* __restrict__ d, size_t n){
  for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x) d[i]=s[i];
}
__global__ void read_k(const float4* __restrict__ s, float* out, size_t n){
  float acc=0; for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x){float4 v=s[i]; acc+=v.x+v.y+v.z+v.w;}
  if(acc==1.2345f) out[0]=acc;
}
void pr(const char* name, R r, const char* unit){ printf("%-34s %9.2f %-7s | %4.0f MHz %6.1f W %3.0f C\n",name,r.val,unit,r.mhz,r.w,r.temp); fflush(stdout);}
int main(int argc,char**argv){
  if(argc>1) secs=atof(argv[1]);
  const char* only = argc>2? argv[2] : "all";
  auto want=[&](const char* g){return !strcmp(only,"all")||strstr(only,g);};
  nvmlInit(); nvmlDeviceGetHandleByIndex(0,&nd);
  cudaDeviceProp p; cudaGetDeviceProperties(&p,0);
  printf("# %s  SM=%d  L2=%d KB  smem/SM=%zu KB  regs/SM=%d  bus=%d bit\n",p.name,p.multiProcessorCount,p.l2CacheSize/1024,p.sharedMemPerMultiprocessor/1024,p.regsPerMultiprocessor,p.memoryBusWidth);
  int SM=p.multiProcessorCount;
  float* dout; CK(cudaMalloc(&dout,1<<24));
  if(want("core")){
    int blocks=SM*12, th=256, iters=4096;
    double w=(double)blocks*th*iters*16*2/1e12;
    pr("FP32 FMA (rdzenie CUDA)", run([&]{fma_k<<<blocks,th>>>(dout,0.999f,1e-7f,iters);},w),"TFLOPS");
    double wh=(double)blocks*th*iters*16*2*2/1e12;
    pr("FP16 HFMA2 (rdzenie CUDA)", run([&]{hfma_k<<<blocks,th>>>((half2*)dout,__floats2half2_rn(0.999f,0.999f),__floats2half2_rn(1e-4f,1e-4f),iters);},wh),"TFLOPS");
  }
  cublasHandle_t h; CK(cublasCreate(&h)); cublasLtHandle_t lt; CK(cublasLtCreate(&lt));
  size_t ws=64<<20; void* wsp; cudaMalloc(&wsp,ws); cublasSetWorkspace(h,wsp,ws);
  int N=8192; double gw=2.0*N*N*N/1e12;
  void *A,*B,*C; CK(cudaMalloc(&A,(size_t)N*N*4)); CK(cudaMalloc(&B,(size_t)N*N*4)); CK(cudaMalloc(&C,(size_t)N*N*4));
  cudaMemset(A,0,(size_t)N*N*4); cudaMemset(B,0,(size_t)N*N*4);
  float one=1,zero=0; half hone=__float2half(1.f), hzero=__float2half(0.f); int ione=1,izero=0;
  auto gemm=[&](cudaDataType ta, cudaDataType tc, cublasComputeType_t ct, const void* al, const void* be, cublasOperation_t opA){
    return [=]{ CK(cublasGemmEx(h,opA,CUBLAS_OP_N,N,N,N,al,A,ta,N,B,ta,N,be,C,tc,N,ct,CUBLAS_GEMM_DEFAULT)); }; };
  if(want("gemm")){
    pr("SGEMM FP32", run(gemm(CUDA_R_32F,CUDA_R_32F,CUBLAS_COMPUTE_32F,&one,&zero,CUBLAS_OP_N),gw),"TFLOPS");
    pr("TF32 tensor (akum. FP32)", run(gemm(CUDA_R_32F,CUDA_R_32F,CUBLAS_COMPUTE_32F_FAST_TF32,&one,&zero,CUBLAS_OP_N),gw),"TFLOPS");
    pr("FP16 tensor, akum. FP32", run(gemm(CUDA_R_16F,CUDA_R_16F,CUBLAS_COMPUTE_32F,&one,&zero,CUBLAS_OP_N),gw),"TFLOPS");
    pr("FP16 tensor, akum. FP16", run(gemm(CUDA_R_16F,CUDA_R_16F,CUBLAS_COMPUTE_16F,&hone,&hzero,CUBLAS_OP_N),gw),"TFLOPS");
    pr("BF16 tensor, akum. FP32", run(gemm(CUDA_R_16BF,CUDA_R_16BF,CUBLAS_COMPUTE_32F,&one,&zero,CUBLAS_OP_N),gw),"TFLOPS");
    pr("INT8 tensor, akum. INT32", run(gemm(CUDA_R_8I,CUDA_R_32I,CUBLAS_COMPUTE_32I,&ione,&izero,CUBLAS_OP_T),gw),"TOPS");
    // FP8 e4m3 przez cublasLt (TN), wyjscie BF16
    cublasLtMatmulDesc_t md; CK(cublasLtMatmulDescCreate(&md,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    cublasOperation_t T=CUBLAS_OP_T, Nn=CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(md,CUBLASLT_MATMUL_DESC_TRANSA,&T,sizeof(T));
    cublasLtMatmulDescSetAttribute(md,CUBLASLT_MATMUL_DESC_TRANSB,&Nn,sizeof(Nn));
    cublasLtMatrixLayout_t la,lb,lc; cublasLtMatrixLayoutCreate(&la,CUDA_R_8F_E4M3,N,N,N); cublasLtMatrixLayoutCreate(&lb,CUDA_R_8F_E4M3,N,N,N); cublasLtMatrixLayoutCreate(&lc,CUDA_R_16BF,N,N,N);
    cublasLtMatmulPreference_t pf; cublasLtMatmulPreferenceCreate(&pf); cublasLtMatmulPreferenceSetAttribute(pf,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&ws,sizeof(ws));
    cublasLtMatmulHeuristicResult_t hr; int nr=0; cublasLtMatmulAlgoGetHeuristic(lt,md,la,lb,lc,lc,pf,1,&hr,&nr);
    if(nr) pr("FP8 e4m3 tensor, akum. FP32", run([&]{CK(cublasLtMatmul(lt,md,&one,A,la,B,lb,&zero,C,lc,C,lc,&hr.algo,wsp,ws,0));},gw),"TFLOPS");
    else printf("FP8: brak algorytmu\n");
  }
  if(want("mem")){
    size_t bytes=1ull<<30; float4 *s,*d; CK(cudaMalloc(&s,bytes)); CK(cudaMalloc(&d,bytes)); cudaMemset(s,0,bytes);
    size_t n=bytes/16; double gb=bytes/1e9;
    pr("VRAM odczyt (kernel)", run([&]{read_k<<<SM*16,512>>>(s,dout,n);},gb),"GB/s");
    pr("VRAM kopia (kernel, R+W)", run([&]{copy_k<<<SM*16,512>>>(s,d,n);},2*gb),"GB/s");
    size_t small=16<<20; double gs=small/1e9;  // 16 MB miesci sie w L2 (32 MB)
    pr("L2 odczyt (16 MB)", run([&]{read_k<<<SM*16,512>>>(s,dout,small/16);},gs),"GB/s");
    cudaFree(s); cudaFree(d);
  }
  if(want("pcie")){
    size_t b=256<<20; void *hp,*hu,*dv; CK(cudaMallocHost(&hp,b)); hu=malloc(b); memset(hu,1,b); CK(cudaMalloc(&dv,b));
    double g=b/1e9;
    pr("PCIe H2D (pinned)", run([&]{cudaMemcpy(dv,hp,b,cudaMemcpyHostToDevice);},g),"GB/s");
    pr("PCIe D2H (pinned)", run([&]{cudaMemcpy(hp,dv,b,cudaMemcpyDeviceToHost);},g),"GB/s");
    pr("PCIe H2D (pageable)", run([&]{cudaMemcpy(dv,hu,b,cudaMemcpyHostToDevice);},g),"GB/s");
    pr("PCIe D2H (pageable)", run([&]{cudaMemcpy(hu,dv,b,cudaMemcpyDeviceToHost);},g),"GB/s");
  }
  return 0;
}
