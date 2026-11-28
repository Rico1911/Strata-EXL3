#!/usr/bin/env python3
"""Isolated host regression for actual stage-lend planner and its existing test cases."""
import argparse
import pathlib
import subprocess
import tempfile
p=argparse.ArgumentParser()
p.add_argument("--cxx",required=True)
p.add_argument("--source",type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[1]/"engine/src/core/expert_source.cpp")
p.add_argument("--baseline",action="store_true")
a=p.parse_args()
s=a.source.read_text(encoding="utf8")
t=(pathlib.Path(__file__).resolve().parents[1]/"engine/tests/core/file_expert_source_test.cpp").read_text(encoding="utf8")
f=s[s.index("int64_t append_stage_lend_regions("):s.index("\nbool exchange_cache_complement(")]
test=t[t.index("void test_split_lend_regions()"):t.index("\nvoid test_resident_exchange()")]
code="""#include <algorithm>
#include <vector>
#include <string>
#include <limits>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
namespace strata::core::detail {
constexpr uint64_t kNoCacheComplement=std::numeric_limits<uint64_t>::max();
"""+f+"}\nvoid require(bool ok,const std::string& msg){if(!ok)throw std::runtime_error(msg);}\n"+test+"""
int main(){try {test_split_lend_regions();std::puts("PASS stage-lend plan tests");return 0;}catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\\n",e.what());return 1;}}
"""
with tempfile.TemporaryDirectory(prefix="stage-lend-test-") as td:
    d=pathlib.Path(td)
    (d/"test.cpp").write_text(code,encoding="utf8")
    subprocess.run([a.cxx,"-std=c++17","-O0",str(d/"test.cpp"),"-o",str(d/"test.exe")],check=True)
    r=subprocess.run([str(d/"test.exe")],capture_output=True,text=True)
    print(r.stdout+r.stderr)
    if a.baseline:
        assert r.returncode==1 and "an over-budget input was accepted or modified" in r.stderr
    else:
        raise SystemExit(r.returncode)
