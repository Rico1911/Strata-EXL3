#!/usr/bin/env python3
"""Compile actual dense upload ownership logic with deterministic CUDA API mocks."""
import argparse
import pathlib
import subprocess
import tempfile

PRE=r'''
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <unordered_set>
#include <stdexcept>
using cudaError_t=int;
using cudaStream_t=void*;
using cudaEvent_t=void*;
constexpr int cudaSuccess=0,cudaMemcpyHostToDevice=1,cudaStreamNonBlocking=1;
#define SCE_API
static int calls=0,fail_at=0;
static std::unordered_set<void*> live;
int op(){return ++calls==fail_at?42:0;}
template<class T> int create(T** p){
    if(op())return 42;
    void* q=std::malloc(1);if(!q)throw std::bad_alloc();
    live.insert(q);*p=reinterpret_cast<T*>(q);return 0;
}
template<class T> int cudaMalloc(T** p,size_t){return create(p);}
int cudaFree(void* p){if(p){if(live.erase(p)!=1)throw std::runtime_error("double free");std::free(p);}return 0;}
int cudaSetDevice(int){return op();}
int cudaMemcpy(void*,const void*,size_t,int){return op();}
int cudaStreamCreateWithFlags(void** p,int){return create(p);}
int cudaEventCreate(void** p){return create(p);}
int cudaStreamSynchronize(void*){return 0;}
int cudaEventDestroy(void* p){return cudaFree(p);}
int cudaStreamDestroy(void* p){return cudaFree(p);}
int cudaGetLastError(){return 0;}
'''
BASE=r'''
int main(){
 Engine g;uint16_t w=0;calls=0;fail_at=3;
 int ok=sce_dense_put(&g,0,8,8,6,&w,&w,&w,8);
 std::printf("BASELINE result=%d outstanding=%zu\n",ok,live.size());
 return !ok && !live.empty()?0:1;
}
'''
FIXED=r'''
void ck(bool b,const char* why){if(!b)throw std::runtime_error(why);}
int put(Engine& g){uint16_t w=0;return sce_dense_put(&g,0,8,8,6,&w,&w,&w,8);}
int main(){
 try{
  Engine a,b;calls=fail_at=0;
  ck(put(a),"initial upload");const int n=calls;const auto count=live.size();auto old=a.dense[0].trellis;
  ck(count==15,"expected 12 allocations, stream and two events");
  for(int i=1;i<=n;++i){
    calls=0;fail_at=i;
    ck(!put(a),"failure accepted");
    ck(live.size()==count&&a.dense[0].trellis==old,"replacement failure leaks or corrupts original");
  }
  for(int i=1;i<=n;++i){
    calls=0;fail_at=i;
    ck(!put(b),"empty slot failure accepted");
    ck(live.size()==count&&!b.dense[0].trellis,"empty slot published or leaked");
  }
  fail_at=0;calls=0;
  for(int i=0;i<8;++i){ck(put(a),"reupload failed");ck(live.size()==count,"reupload leak");}
  ck(put(b),"second owner upload");ck(live.size()==2*count&&a.dense[0].trellis!=b.dense[0].trellis,"shared ownership");
  release_dense(a.dense[0]);ck(live.size()==count&&b.dense[0].trellis,"close affects other owner");
  release_dense(b.dense[0]);ck(live.empty(),"close leak");
  std::printf("PASS %d failure points each for empty and occupied slot; repeated uploads, independent owners, release\n",n);
  return 0;
 }catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s (call=%d fail=%d live=%zu)\n",e.what(),calls,fail_at,live.size());return 1;}
}
'''
def main():
 p=argparse.ArgumentParser();p.add_argument("--cxx",required=True);p.add_argument("--cu",type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[1]/"engine/src/cuda_experts/exl3_cuda_experts.cu");p.add_argument("--inc",type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[1]/"engine/src/cuda_experts/exl3_cuda_prefill.inc");p.add_argument("--baseline",action="store_true");a=p.parse_args()
 c=a.cu.read_text(encoding="utf8");s=a.inc.read_text(encoding="utf8")
 if a.baseline:
  x=s[s.index("struct DenseMat {"):s.index("__global__ void dense_pre_kernel")]
  code=PRE+x+"struct Engine {int dev=0;};\n"
 else:
  x=c[c.index("struct DenseMat {"):c.index("struct Engine {")]
  code=PRE+x+"struct Engine {int dev=0; DenseMat dense[4];};\n"
 f=s[s.index("SCE_API int sce_dense_put("):s.index("// rows x [rows]")]
 code+=f+(BASE if a.baseline else FIXED)
 with tempfile.TemporaryDirectory(prefix="exl3-dense-owner-") as d:
  cpp=pathlib.Path(d)/"test.cpp";exe=pathlib.Path(d)/"test.exe";cpp.write_text(code,encoding="utf8")
  subprocess.run([a.cxx,"-std=c++17","-O0",str(cpp),"-o",str(exe)],check=True)
  return subprocess.run([str(exe)]).returncode
if __name__=="__main__":raise SystemExit(main())
