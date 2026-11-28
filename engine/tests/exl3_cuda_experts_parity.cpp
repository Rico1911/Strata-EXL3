#include "strata/artifact/exl3_blob_source.hpp"
#include "strata/kernels/cpu/exl3_expert.hpp"
#include "strata/cuda_experts/cuda_experts_abi.h"
#include <windows.h>
#ifdef SCE_HIP_BRIDGE
#include <hip/hip_runtime_api.h>
#include <cstring>
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <chrono>
#include <stdexcept>
template<class T> T sym(HMODULE m,const char* n){auto p=GetProcAddress(m,n);if(!p)throw std::runtime_error(n);return reinterpret_cast<T>(p);}
int main(int argc,char**argv){
 if(argc!=3)return 2;
 HMODULE dll=LoadLibraryA(argv[1]);if(!dll){printf("LoadLibrary failed %lu\n",GetLastError());return 1;}
 auto version=sym<sce_abi_version_fn>(dll,"sce_abi_version");
 auto info=sym<sce_device_info_fn>(dll,"sce_device_info");
 auto open=sym<sce_open_fn>(dll,"sce_open");
 auto close=sym<sce_close_fn>(dll,"sce_close");
 auto put=sym<sce_put_fn>(dll,"sce_put");
 auto get=sym<sce_get_fn>(dll,"sce_get");
 auto xrows=sym<sce_rows_fn>(dll,"sce_x_rows");
 auto outrows=sym<sce_rows_fn>(dll,"sce_out_rows");
 auto launch=sym<sce_launch_fn>(dll,"sce_launch");
 auto wait=sym<sce_wait_fn>(dll,"sce_wait");
 auto probe=sym<sce_probe_fn>(dll,"sce_probe");
 char name[256]={},err[512]={};uint64_t fr=0,tot=0;
 if(version()!=SCE_ABI_VERSION||!info(0,name,256,&fr,&tot)||fr<512ull*1024*1024){puts("device/ABI/memory check failed");return 1;}
 printf("device %s free %.1f MiB\n",name,fr/1048576.);
 strata::Exl3BlobReader rd(argv[2]);if(!rd.ok())return 1;auto& d=rd.desc();
 SceDesc sd{};sd.H=d.gate.in();sd.FF=d.gate.out();sd.cb=d.gate.cb;sd.blob_bytes=d.blob_bytes;
 const strata::core::Exl3RoleDesc* roles[]={&d.gate,&d.up,&d.down};
 for(int i=0;i<3;++i){sd.tr[i]=(uint32_t)roles[i]->trellis_off;sd.su[i]=(uint32_t)roles[i]->suh_off;sd.sv[i]=(uint32_t)roles[i]->svh_off;sd.bits[i]=roles[i]->bits;if(roles[i]->frac||roles[i]->cb!=sd.cb)return 1;}
 constexpr int ns=8,mr=8,me=64;int H=sd.H;
 void* h=open(0,&sd,ns,me,mr,err,sizeof(err));if(!h){printf("open failed %s\n",err);return 1;}
 struct Guard{void* h;sce_close_fn f;~Guard(){f(h);}} guard{h,close};
 std::vector<std::vector<uint8_t>> blobs(ns,std::vector<uint8_t>(d.blob_bytes));
 for(int s=0;s<ns;++s){int l=(s*13)%48,e=(s*73+1)%512;if(!rd.copy_blob(l,e,blobs[s].data())||!put(h,s,blobs[s].data())){printf("upload failed %d\n",s);return 1;}}
 std::vector<uint8_t> back(d.blob_bytes);
 for(int slot=0;slot<ns;++slot)if(!get(h,slot,back.data())||back!=blobs[slot]){puts("blob roundtrip FAIL");return 1;}
 auto bad=sd;bad.tr[0]=(uint32_t)sd.blob_bytes;
 if(void* wrong=open(0,&bad,1,1,1,err,sizeof(err))){close(wrong);puts("invalid descriptor accepted");return 1;}
 if(probe(0,1024,nullptr,nullptr,nullptr)||get(h,-1,back.data())||put(h,0,nullptr)||wait(h)){puts("invalid API call accepted");return 1;}
 auto tcopy=std::chrono::steady_clock::now();
 for(int rep=0;rep<40;++rep)if(!get(h,rep%ns,back.data()))return 1;
 printf("8 blob roundtrips byte-exact; D2H blob %.4f ms/2.477 MB (pageable destination)\n",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tcopy).count()/40);
 std::mt19937 rng(7);std::uniform_real_distribution<float> dist(-.6f,.6f);double worst=0;int count=0;
 int case_index=0;
 for(int n:{1,3,8,32,64,4,8,16,8}){
  const bool grouped_case=case_index++>=5;
  int nr=std::min(n,mr);float* x=xrows(h);for(int j=0;j<nr*H;++j)x[j]=dist(rng);
  std::vector<int32_t> slots(n),rows(n);for(int i=0;i<n;++i){slots[i]=grouped_case?(((case_index==9?i%(n/2):i/2)+case_index)%ns):(i*5+3)%ns;rows[i]=(i*3)%nr;}
  if(!launch(h,n,slots.data(),rows.data(),nr)){printf("launch failed n=%d\n",n);return 1;}
  if(launch(h,n,slots.data(),rows.data(),nr)||put(h,0,blobs[0].data())||get(h,0,back.data())){puts("busy guard FAIL");return 1;}
  if(!wait(h)){printf("wait failed n=%d\n",n);return 1;}
  double wr=0;std::vector<float> ref(H);
  for(int i=0;i<n;++i){if(!strata::kernels::cpu::exl3_expert_ffn_reference(d,blobs[slots[i]].data(),x+rows[i]*H,1,ref.data()))return 1;
   double num=0,den=0;const float* y=outrows(h)+i*H;
   for(int j=0;j<H;++j){if(!std::isfinite(y[j])||!std::isfinite(ref[j])){puts("nonfinite");return 1;}double diff=(double)y[j]-ref[j];num+=diff*diff;den+=(double)ref[j]*ref[j];}
   double rel=std::sqrt(num/std::max(den,1e-30));wr=std::max(wr,rel);worst=std::max(worst,rel);++count;
  }
  auto t=std::chrono::steady_clock::now();for(int rep=0;rep<20;++rep)if(!launch(h,n,slots.data(),rows.data(),nr)||!wait(h))return 1;
  double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count()/20;
  printf("n=%d rows=%d worst_rel=%.6g full_roundtrip_ms=%.4f\n",n,nr,wr,ms);fflush(stdout);
 }
 #ifdef SCE_HIP_BRIDGE
 int count_amd=0;
 if(hipGetDeviceCount(&count_amd)!=hipSuccess||count_amd<2){puts("HIP devices missing");return 1;}
 for(int dev=0;dev<2;++dev){
   if(hipSetDevice(dev)!=hipSuccess)return 1;
   hipDeviceProp_t p{};if(hipGetDeviceProperties(&p,dev)!=hipSuccess)return 1;
   const size_t bytes=H*sizeof(float);
   float *gpu=nullptr,*host=nullptr;
   if(hipMalloc((void**)&gpu,bytes)!=hipSuccess)return 1;
   if(hipHostMalloc((void**)&host,bytes,hipHostMallocDefault)!=hipSuccess){hipFree(gpu);return 1;}
   std::vector<float> input(H),ref(H),check(H);
   for(auto& v:input)v=dist(rng);
   if(hipMemcpy(gpu,input.data(),bytes,hipMemcpyHostToDevice)!=hipSuccess)return 1;
   int32_t slot=dev,row=0;
   auto one=[&](){
     if(hipSetDevice(dev)!=hipSuccess||hipMemcpy(host,gpu,bytes,hipMemcpyDeviceToHost)!=hipSuccess)return false;
     memcpy(xrows(h),host,bytes);
     if(!launch(h,1,&slot,&row,1)||!wait(h))return false;
     memcpy(host,outrows(h),bytes);
     return hipSetDevice(dev)==hipSuccess&&hipMemcpy(gpu,host,bytes,hipMemcpyHostToDevice)==hipSuccess;
   };
   if(!one()||hipMemcpy(check.data(),gpu,bytes,hipMemcpyDeviceToHost)!=hipSuccess)return 1;
   if(!strata::kernels::cpu::exl3_expert_ffn_reference(d,blobs[slot].data(),input.data(),1,ref.data()))return 1;
   double num=0,den=0;for(int i=0;i<H;++i){if(!std::isfinite(check[i]))return 1;double df=check[i]-ref[i];num+=df*df;den+=(double)ref[i]*ref[i];}
   double rel=sqrt(num/std::max(den,1e-30));if(rel>1e-4)return 1;
   double elapsed=0;
   for(int rep=0;rep<20;++rep){
      if(hipMemcpy(gpu,input.data(),bytes,hipMemcpyHostToDevice)!=hipSuccess)return 1;
      auto t=std::chrono::steady_clock::now();if(!one())return 1;
      elapsed+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
   }
   hipHostFree(host);hipFree(gpu);
   printf("HIP%d %s -> host -> CUDA FFN -> host -> HIP%d: PASS rel %.6g avg %.4f ms\n",dev,p.name,dev,rel,elapsed/20);
 }
 #endif
 double up=0,down=0,rt=0;if(probe(0,16*1024*1024,&up,&down,&rt))printf("PCIe pinned H2D %.3f GB/s D2H %.3f GB/s 10KiB CUDA-host roundtrip %.2f us\n",up,down,rt);
 printf("CUDA real expert FFN parity: %s %d rows worst_rel %.6g (threshold 1e-4)\n",worst<=1e-4?"PASS":"FAIL",count,worst);return worst<=1e-4?0:1;
}

