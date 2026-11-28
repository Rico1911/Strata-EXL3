#!/usr/bin/env python3
"""Run the actual Windows verification-handle block against real Win32 files."""
import argparse
import pathlib
import subprocess
import tempfile

PRE=r'''
#include <windows.h>
#include <vector>
#include <string>
#include <thread>
#include <cstdio>
#include <stdexcept>
HANDLE acquire(const std::vector<std::string>& paths_, size_t fi) {
'''
POST=r'''
    return h;
}
char read_one(HANDLE h) {
    if(!h || h==INVALID_HANDLE_VALUE) return '?';
    LARGE_INTEGER p{};DWORD n=0;char c=0;
    if(!SetFilePointerEx(h,p,nullptr,FILE_BEGIN) || !ReadFile(h,&c,1,&n,nullptr) || n!=1) return '?';
    return c;
}
DWORD handles() {DWORD n=0;if(!GetProcessHandleCount(GetCurrentProcess(),&n))throw std::runtime_error("handle count");return n;}
int main(int argc,char** argv) {
    if(argc!=3)return 2;
    const std::vector<std::string> a{argv[1]}, b{argv[2]}, missing{std::string(argv[2])+".absent"};
    // Initialize thread runtime before measuring.
    std::thread([]{}).join();
    const DWORD before=handles();
    bool content_ok=true;
    for(int i=0;i<64;++i) {
        std::thread t([&] {
            HANDLE h=acquire(a,0);
            if(read_one(h)!='A'||acquire(a,0)!=h)content_ok=false;
            if(read_one(acquire(b,0))!='B')content_ok=false;
            if(acquire(missing,0)!=nullptr)content_ok=false;
            if(read_one(acquire(a,0))!='A')content_ok=false;
        });
        t.join();
    }
    const DWORD after=handles();
    std::printf("HANDLE_COUNT before=%lu after=%lu delta=%ld\n",(unsigned long)before,(unsigned long)after,(long)after-(long)before);
    std::printf("PATH_SWITCH_AND_RETRY %s\n",content_ok?"PASS":"FAIL");
    return content_ok && after==before ? 0:1;
}
'''
def main():
    p=argparse.ArgumentParser();p.add_argument("--cxx",required=True);p.add_argument("--source",type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[1]/"engine/src/core/expert_source.cpp");p.add_argument("--baseline",action="store_true");a=p.parse_args()
    s=a.source.read_text(encoding="utf8")
    start=s.index("        // One synchronous, thread-owned handle per shard file:")
    end=s.index("        if (h == nullptr) return;   // could not open this shard on this thread",start)
    block=s[start:end]
    with tempfile.TemporaryDirectory(prefix="exl3-verify-handles-") as d:
        t=pathlib.Path(d);cpp=t/"test.cpp";exe=t/"test.exe";cpp.write_text(PRE+block+POST,encoding="utf8")
        (t/"a.bin").write_bytes(b"A");(t/"b.bin").write_bytes(b"B")
        subprocess.run([a.cxx,"-std=c++17","-O0",str(cpp),"-o",str(exe)],check=True)
        r=subprocess.run([str(exe),str(t/"a.bin"),str(t/"b.bin")],capture_output=True,text=True)
        print(r.stdout+r.stderr,flush=True)
        if a.baseline:
            assert r.returncode==1 and "PATH_SWITCH_AND_RETRY FAIL" in r.stdout and "delta=64" in r.stdout
            return 0
        return r.returncode
if __name__=="__main__":raise SystemExit(main())
