#!/usr/bin/env python3
"""Fault injection of the actual stage_exl3 implementation with host-only GPU mocks."""
import argparse
import pathlib
import subprocess
import tempfile
PRELUDE=r'''
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <string>
#include <vector>
#include <stdexcept>
#include <algorithm>
using cudaError_t = int;
constexpr int cudaSuccess=0, cudaMemcpyHostToDevice=1;
static int calls=0,fail_copy=0;
cudaError_t cudaMemcpy(void* dst,const void* src,size_t bytes,int kind) {
    if(kind!=cudaMemcpyHostToDevice || !dst || !src || !bytes) throw std::runtime_error("bad copy");
    if (++calls==fail_copy) return 42;
    std::memcpy(dst,src,bytes);return cudaSuccess;
}
const char* cudaGetErrorString(cudaError_t rc) {return rc==42?"injected copy failure":"unknown";}
enum class Xf {None,SplitQ,SplitK};
enum class Vr {None,Out,OutV,In};
struct RoleSpec {Xf xf=Xf::None;Vr vr=Vr::None;};
struct ModelGeometry {
    int64_t ssm_k_heads=1,ssm_v_heads=1,ssm_state_size=16,ssm_conv_channels=16,ssm_value_dim=16;
};
struct Exl3Linear {
    int ki=2,nj=5,bits=4,frac=0,cb=0;
    const uint16_t *trellis=nullptr,*suh=nullptr,*svh=nullptr;
    int in() const {return ki*16;}
    int out() const {return nj*16;}
    int words() const {return 64;}
};
struct Model {
    std::vector<uint16_t> tr,su,sv;
    Model():tr(2*5*64,123),su(32,456),sv(80,789) {}
    bool has(const std::string&) const {return true;}
    Exl3Linear linear(const std::string&) {Exl3Linear l;l.trellis=tr.data();l.suh=su.data();l.svh=sv.data();return l;}
};
struct Exl3Dense {
    struct Impl {
        Model model;
        uint64_t exl3_bytes=17;
        std::vector<std::vector<uint8_t>> allocs;
        void* alloc(size_t n) {allocs.emplace_back(n);return allocs.back().data();}
    };
};
template<class T> void reorder_v_blocks(T*,int64_t,int64_t,int64_t,int64_t,int64_t) {
    throw std::runtime_error("unexpected reorder");
}
namespace strata {namespace kernels {
    struct Exl3Mat {uint16_t *trellis=nullptr,*suh=nullptr,*svh=nullptr;int ki=0,nj=0,bits=0,frac=0,cb=0;};
}}
enum class WeightKind {Verbatim};
struct WeightRef {void* exl3=nullptr;int64_t ne0=0,ne1=0,elements=0;WeightKind kind=WeightKind::Verbatim;};
struct WeightTable {
    int sets=0;WeightRef last;
    void set(const std::string&,WeightRef w) {++sets;last=w;}
    ~WeightTable(){delete static_cast<strata::kernels::Exl3Mat*>(last.exl3);}
};
void check(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
'''
MAIN=r'''
int main() {
  try {
    for (Xf mode : {Xf::None, Xf::SplitQ, Xf::SplitK}) {
      const char* name=mode==Xf::None?"full":mode==Xf::SplitQ?"splitQ":"splitK";
      for (int fail=1;fail<=3;++fail) {
        Exl3Dense::Impl im;RoleSpec r;r.xf=mode;ModelGeometry g;WeightTable wt;std::string err;
        calls=0;fail_copy=fail;
        check(!stage_exl3(im,r,g,"source","test.weight",wt,err),"copy error accepted");
        check(calls==fail,"copied after failure");
        check(wt.sets==0,"published incomplete weight");
        check(im.exl3_bytes==17,"published incorrect VRAM accounting");
        const char* component=fail==1?"trellis":fail==2?"suh":"svh";
        check(err.find("test.weight")!=std::string::npos && err.find(component)!=std::string::npos &&
              err.find("injected copy failure")!=std::string::npos,"missing error context");
        std::printf("PASS %s copy failure %d\n",name,fail);
      }
      Exl3Dense::Impl im;RoleSpec r;r.xf=mode;ModelGeometry g;WeightTable wt;std::string err;
      calls=0;fail_copy=0;
      check(stage_exl3(im,r,g,"source","test.weight",wt,err),"normal upload failed");
      check(calls==3 && wt.sets==1,"normal upload did not publish");
      int nj=mode==Xf::None?5:mode==Xf::SplitQ?4:1;
      auto* m=static_cast<strata::kernels::Exl3Mat*>(wt.last.exl3);
      check(m && m->nj==nj && m->ki==2,"wrong descriptor");
      check(im.exl3_bytes==17+2*nj*64*2+32*2+nj*16*2,"wrong byte accounting");
      check(m->trellis[0]==123 && m->suh[0]==456 && m->svh[0]==789,"wrong uploaded values");
      std::printf("PASS %s successful upload\n",name);
    }
    return 0;
  }catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
'''
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cxx",required=True)
    p.add_argument("--source",type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[1]/"engine/src/core/exl3_dense.cpp")
    args=p.parse_args()
    s=args.source.read_text(encoding="utf8")
    a=s.index("bool stage_exl3(");b=s.index("\n}  // namespace",a)
    with tempfile.TemporaryDirectory(prefix="exl3-dense-upload-") as d:
        cpp=pathlib.Path(d)/"test.cpp";exe=pathlib.Path(d)/"test.exe"
        cpp.write_text(PRELUDE+s[a:b]+MAIN,encoding="utf8")
        subprocess.run([args.cxx,"-std=c++17","-O0",str(cpp),"-o",str(exe)],check=True)
        return subprocess.run([str(exe)]).returncode
if __name__=="__main__":raise SystemExit(main())
