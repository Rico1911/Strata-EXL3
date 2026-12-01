#!/usr/bin/env python3
"""Build and run synthetic EXL3 manifest regressions without a GPU or model."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TESTS = ("exl3_blob_guard_test", "exl3_manifest_inventory_test",
         "exl3_ngram_probe_test", "exl3_dense_probe_test")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="clang++")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="exl3-manifest-") as directory:
        for name in TESTS:
            exe = Path(directory) / (name + (".exe" if os.name == "nt" else ""))
            source = ROOT / "engine" / "tests" / (name + ".cpp")
            subprocess.run([args.cxx, "-O2", "-std=c++17", "-I",
                            str(ROOT / "engine" / "include"), str(source),
                            "-o", str(exe)], check=True)
            subprocess.run([str(exe)], cwd=directory, check=True)
            print(name + ": PASS", flush=True)

if __name__ == "__main__":
    main()
