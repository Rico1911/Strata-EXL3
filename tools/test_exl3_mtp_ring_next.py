#!/usr/bin/env python3
"""Exercise the actual pre-ring verdict and token append statements on the host."""
import argparse
import pathlib
import re
import subprocess
import tempfile

PRELUDE=r'''
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <stdexcept>
using std::size_t;
struct Blk {bool rd;int n,keep,f;int32_t nx=0;};
struct BSlot {size_t rd_at;std::vector<int32_t> rd,pm_rtok;};
struct Group {std::vector<int32_t> tok;};
void actual(Blk& blk,BSlot& sl,Group& G,const int32_t* outb) {
'''
MAIN=r'''
}
void run(const char* name,Blk b,BSlot sl,Group g,std::vector<int32_t> picked,std::vector<int32_t> want) {
    actual(b,sl,g,picked.data());
    if (sl.pm_rtok!=want) {
        std::fprintf(stderr,"FAIL %s: got",name);
        for (auto x:sl.pm_rtok) std::fprintf(stderr," %d",x);
        std::fprintf(stderr," expected");
        for(auto x:want) std::fprintf(stderr," %d",x);
        std::fprintf(stderr,"\n");throw std::runtime_error("ring token mismatch");
    }
    std::printf("PASS %s\n",name);
}
int main(){
 try {
    run("single prompt row",{true,1,1,0},{0,{22,33},{}},{{11}},{99},{22});
    run("intermediate read block",{true,3,1,1},{0,{22,33,44,55},{}},{{999,11,22,33}},{999,91,92,93},{22,33,44});
    run("later read cursor",{true,2,1,0},{3,{22,33,44,55,66,77},{}},{{44,55}},{91,92},{55,66});
    run("final prompt block",{true,3,1,0},{1,{11,22,33},{}},{{11,22,33}},{91,92,93},{22,33,93});
    run("final single row",{true,1,1,0},{2,{22,33},{}},{{33}},{99},{99});
    run("normal decode unchanged",{false,3,2,1},{0,{},{}},{{999,11,22,33}},{999,91,92,93},{91,92});
    return 0;
 }catch(const std::exception&){return 1;}
}
'''
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cxx",required=True)
    p.add_argument("--source",type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[1]/"engine/src/program/generate.cpp")
    args=p.parse_args()
    s=args.source.read_text(encoding="utf-8")
    start=s.index("auto pmtp_verdict =")
    end=s.index("while (!blk.rd",start)
    a=s.index("if (blk.rd)",start)
    early=s[a:end].strip()
    assert early.startswith("if (blk.rd)") and len(early)<1800
    append=re.search(r"for \(int j = 0; j < cnt; \+\+j\)\s+rs\.pm_rtok\.push_back\([^;]+;",s[end:])
    assert append
    code=PRELUDE+early+"\nconst int cnt=blk.keep; BSlot& rs=sl;\n"+append.group(0)+"\n"+MAIN
    with tempfile.TemporaryDirectory(prefix="exl3-ring-next-") as d:
        cpp=pathlib.Path(d)/"test.cpp";exe=pathlib.Path(d)/"test.exe"
        cpp.write_text(code,encoding="utf-8")
        subprocess.run([args.cxx,"-std=c++17","-O0",str(cpp),"-o",str(exe)],check=True)
        return subprocess.run([str(exe)]).returncode
if __name__=="__main__":raise SystemExit(main())
