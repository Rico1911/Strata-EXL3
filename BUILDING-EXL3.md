# Building and testing EXL3 (experimental)

Initial preview is source only. The original Strata source and CMake backend configuration are retained; this is not an installer package. The first target is Windows x64, AMD gfx1201 via ROCm/HIP, with optional NVIDIA SM86 CUDA expert workers. Original local machine-specific build scripts and production launchers are intentionally not distributed.

Read the existing upstream documentation in `docs/`, and inspect the available build options in `engine/CMakeLists.txt` and `engine/cmake/` against your SDK. The lab was built with ROCm SDK 10.2 on Windows; matching toolchain versions and correct architecture flags are essential. A portable end-to-end setup recipe and separately tested public build are a priority. Please do not assume upstream installers or binaries include the new code.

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
```

These use extracted production functions and host mocks; they are not GPU/inference tests. See the public CI result for the actual run. Native backend tests and model parity are separate requirements. No model weights or private model paths are included. Do not claim full Windows EXL3 quality acceptance from these tests.
