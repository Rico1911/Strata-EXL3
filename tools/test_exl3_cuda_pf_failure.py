#!/usr/bin/env python3
"""Exercise actual CUDA prefill launch/wait host control flow with deterministic CUDA fault mocks."""
import argparse
import os
import pathlib
import re
import subprocess
import tempfile

PRE=r'''
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
using cudaStream_t=void*;
using cudaEvent_t=void*;
using cudaError_t=int;
constexpr int cudaSuccess=0,cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2;
constexpr int kPfRows=64,kPfCtx=2;
static int calls=0,fail_at=0,drained=0;
static bool fail_sync=false,fail_wait=false;
static bool queued[4]={};
int idx(void* st){return int(reinterpret_cast<uintptr_t>(st));}
int op(void* st) {if (++calls==fail_at) return 42;queued[idx(st)]=true;return 0;}
int cudaSetDevice(int){return 0;}
int cudaEventRecord(void*,void* st){return op(st);}
int cudaMemcpyAsync(void*,const void*,size_t,int,void* st){return op(st);}
int cudaStreamWaitEvent(void* st,void*,int){return op(st);}
int cudaPeekAtLastError(){return ++calls==fail_at?42:0;}
int cudaGetLastError(){return 0;}
int cudaStreamSynchronize(void* st){++drained;queued[idx(st)]=false;return fail_sync?42:0;}
int cudaEventSynchronize(void*){if(fail_wait)return 42;for(auto& b:queued)b=false;return 0;}
int cudaEventElapsedTime(float* out,void*,void*){*out=1;return 0;}
struct PfArgs {void* cache;size_t stride;int groups;int32_t *g_slot,*g_row0,*row_tok,*g_rb0;int tr[3],su[3],sv[3],H,FF,rb_base,scratch_row0;};
struct Engine {int dev=0,slots=2;void* cache=nullptr;size_t stride=0;struct{int H=128,FF=128,tr[3]={},su[3]={},sv[3]={};} d;};
#define SCE_API
'''
POST=r'''
static PfState state;
PfState* pf_of(Engine*,int){return &state;}
static int32_t hm[1024]={},dm[1024]={};
static uint16_t dx[512*128]={},xr[512*128*2]={},hr[512*128]={},dy[512*128]={},x[512*128]={},y[512*128]={};
static int32_t meta[517]={};
void reset(){
 state=PfState{};state.max_tokens=512;state.max_rows=512;state.max_groups=2;state.scratch_rows=512;
 state.h_meta=hm;state.d_meta=dm;state.d_x=dx;state.d_xr=xr;state.d_hr=hr;state.d_y=dy;
 state.st=(void*)1;state.st2=(void*)2;state.st3=(void*)3;
 meta[0]=0;meta[1]=1;meta[2]=0;meta[3]=256;meta[4]=512;
 for(int i=0;i<512;++i)meta[5+i]=i;
 calls=fail_at=drained=0;fail_sync=fail_wait=false;for(auto& b:queued)b=false;
}
void ck(bool x,const char* msg){if(!x)throw std::runtime_error(msg);}
bool clean(){return !queued[1]&&!queued[2]&&!queued[3]&&!state.pending;}
int launch(Engine& e,int n=512){return sce_pf_launch(&e,0,n,2,512,meta,x,y);}
int main(){
 Engine e;
 try {
  reset();fail_at=2;
  ck(!launch(e),"copy failure not reported");
  ck(clean()&&drained==3,"partial launch leaves queued work");
  reset();ck(launch(e),"normal launch");int n=calls;
  ck(!launch(e),"busy guard");ck(sce_pf_wait(&e,0,nullptr),"normal wait");
  ck(launch(e,-512)&&sce_pf_wait(&e,0,nullptr),"valid x reuse");
  reset();ck(!launch(e,-512),"reuse without upload");
  ck(!launch(e,INT_MIN),"INT_MIN accepted");
  for(int i=1;i<=n;++i){
   reset();fail_at=i;
   ck(!launch(e),"injected enqueue error not reported");
   ck(clean()&&drained==3,"partial launch leaves queued work");
   fail_at=0;ck(!launch(e,-512),"invalid x reuse after failure");
   ck(launch(e)&&sce_pf_wait(&e,0,nullptr),"retry after clean failure");
  }
  reset();ck(launch(e),"wait failure setup");fail_wait=true;
  ck(!sce_pf_wait(&e,0,nullptr),"wait failure ignored");
  ck(clean()&&drained==3,"wait failure not drained");
  fail_wait=false;ck(!launch(e,-512),"reuse after failed wait");
  ck(launch(e)&&sce_pf_wait(&e,0,nullptr),"retry after wait");
  reset();fail_at=2;fail_sync=true;ck(!launch(e),"sync failure setup");fail_at=0;fail_sync=false;
  ck(drained==3&&!launch(e),"undrainable context reused");
  std::printf("PASS %d enqueue failure points, wait failure, reuse, busy, INT_MIN, retry, poison guard\n",n);
  return 0;
 }catch(const std::exception& ex){std::fprintf(stderr,"FAIL: %s (call %d, fail_at %d)\n",ex.what(),calls,fail_at);return 1;}
}
'''
def main():
 p=argparse.ArgumentParser();p.add_argument("--cxx",required=True);p.add_argument("--source",type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[1]/"engine/src/cuda_experts/exl3_cuda_prefill.inc");p.add_argument("--baseline",action="store_true");a=p.parse_args()
 s=a.source.read_text(encoding="utf8")
 state=s[s.index("struct PfState {"):s.index("constexpr int kPfCtx")]
 funcs=s[s.index("SCE_API int sce_pf_launch("):s.index("// the last finished call")]
 funcs,n=re.subn(r"\bpf_(prep|gu|down)<<<[^\n]+;",r"queued[idx(p->st)]=true;",funcs);assert n==3
 code=PRE+state+"PfState* pf_of(Engine*,int);\n"+funcs+(POST if "int scratch_rows" in state else POST.replace(";state.scratch_rows=512",""))
 with tempfile.TemporaryDirectory(prefix="exl3-pf-errors-") as td:
  cpp=pathlib.Path(td)/"test.cpp";exe=pathlib.Path(td)/"test.exe";cpp.write_text(code,encoding="utf8")
  subprocess.run([a.cxx,"-std=c++17","-O0",str(cpp),"-o",str(exe)],check=True)
  for xp in ("0","1"):
   env=dict(os.environ,STRATA_EXL3_CUDA_PF_XPARTS=xp,STRATA_EXL3_CUDA_PF_PARTS="4")
   r=subprocess.run([str(exe)],env=env,capture_output=True,text=True)
   print("XPARTS="+xp,r.stdout+r.stderr,flush=True)
   if a.baseline:
    assert r.returncode!=0 and "partial launch leaves queued work" in r.stderr
   elif r.returncode:return r.returncode
 return 0
if __name__=="__main__":raise SystemExit(main())
