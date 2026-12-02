# Building and testing EXL3 (experimental)

Initial preview is source only. The original Strata source and CMake backend configuration are retained; this is not an installer package. The first target is Windows x64, AMD gfx1201 via ROCm/HIP, with optional NVIDIA SM86 CUDA expert workers. Original local machine-specific build scripts and production launchers are intentionally not distributed.

Read the existing upstream documentation in `docs/`, and inspect the available build options in `engine/CMakeLists.txt` and `engine/cmake/` against your SDK. The lab was built with ROCm SDK 10.2 on Windows; matching toolchain versions and correct architecture flags are essential. The portable compile recipe below is a release candidate; public native builds must pass before binary distribution. Please do not assume upstream installers or binaries include the new code.

## Small CPU-only regression tests

From the repository root, with Python 3 and a C++17 compiler:

```sh
python tools/test_exl3_dense_upload.py --cxx clang++
python tools/test_exl3_mtp_scratch_alloc.py --cxx clang++
python tools/test_exl3_mtp_ring_next.py --cxx clang++
python tools/test_exl3_cuda_dense_owner.py --cxx clang++
python tools/test_exl3_cuda_pf_failure.py --cxx clang++
python tools/test_exl3_verify_handles.py --cxx clang++
python tools/test_stage_lend_cap.py --cxx clang++
python tools/test_exl3_manifest_guards.py --cxx clang++
```

These use extracted production functions and host mocks; they are not GPU/inference tests. See the public CI result for the actual run. Native backend tests and model parity are separate requirements. No model weights or private model paths are included. Do not claim full Windows EXL3 quality acceptance from these tests.

## Native Windows compile candidates

Install Visual Studio 2022 C++ Build Tools, CMake 3.24+, Ninja and the vendor development SDK. The lab HIP toolchain was a ROCm 10.2 nightly; the public compile candidate uses pinned stable ROCm 10.2.0. The CUDA compile candidate uses CUDA 13.2.0. The public build workflow must establish compatibility; neither compilation nor host CI establishes hardware correctness.

AMD SDK documentation: https://rocm.docs.amd.com/en/latest/install/rocm.html

NVIDIA SDK documentation: https://docs.nvidia.com/cuda/archive/13.2.0/cuda-installation-guide-microsoft-windows/

From PowerShell at the repo root, supply your installed SDK development root (not your model directory):

    ./tools/build-exl3-windows.ps1 -Backend hip -SdkRoot <ROCm-development-root> -BuildDir build-hip
    ./tools/build-exl3-windows.ps1 -Backend cuda -SdkRoot <CUDA-toolkit-root> -BuildDir build-cuda

The HIP root must contain lib/llvm/bin/clang++.exe and device bitcode; CUDA must contain bin/nvcc.exe. Replace the placeholders with actual paths, quote paths containing spaces, and use fresh build directories. The build targets gfx1201 and SM86 respectively; AVX2 CPU baseline. A compile-only executable requires the matching runtime libraries and is not an installer. A successful build alone is not model parity, capacity or speed validation.

GitHub Actions runs the synthetic manifest tests on Linux and Windows; separate Windows compile jobs install the pinned SDKs on hosted runners, build the executable and upload temporary compile-only candidates with a commit and checksum. No private lab machine is a public runner.
