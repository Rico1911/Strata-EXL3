/* include/strata/cuda_experts/cuda_experts_abi.h - the C ABI of strata_cuda_experts.dll (src/cuda_experts/).
 *
 * A separately compiled NVIDIA expert engine for the EXL3 port: the HIP-built engine loads the DLL at run time
 * (LoadLibrary / GetProcAddress) and only ever sees opaque handles, plain C types and host pointers, so the CUDA and
 * HIP runtimes never share headers or symbols.  No cross-vendor P2P: activations and results move through the
 * DLL's own pinned host buffers.  Plain C, no includes beyond stdint. */
#ifndef STRATA_CUDA_EXPERTS_ABI_H
#define STRATA_CUDA_EXPERTS_ABI_H
#include <stdint.h>

#define SCE_ABI_VERSION 1
#if defined(_WIN32)
#if defined(SCE_BUILD_DLL)
#define SCE_API __declspec(dllexport)
#else
#define SCE_API
#endif
#else
#define SCE_API __attribute__((visibility("default")))
#endif

/* one canonical EXL3 expert blob: byte offsets of the planes (gate 0, up 1, down 2) inside it */
typedef struct SceDesc {
    uint32_t tr[3], su[3], sv[3];
    int32_t H, FF, bits[3], cb;
    uint64_t blob_bytes;
} SceDesc;

#ifdef __cplusplus
extern "C" {
#endif
typedef int (*sce_abi_version_fn)(void);
typedef int (*sce_device_count_fn)(void);
typedef int (*sce_device_info_fn)(int dev, char* name, int name_len, uint64_t* free_bytes, uint64_t* total_bytes);
typedef int (*sce_probe_fn)(int dev, uint64_t bytes, double* h2d_gbs, double* d2h_gbs, double* rt_us);
typedef void* (*sce_open_fn)(int dev, const SceDesc* desc, int slots, int max_entries, int max_rows, char* err, int err_len);
typedef void (*sce_close_fn)(void* h);
typedef int (*sce_put_fn)(void* h, int slot, const void* blob);
typedef int (*sce_get_fn)(void* h, int slot, void* blob);
typedef float* (*sce_rows_fn)(void* h);
typedef int (*sce_launch_fn)(void* h, int n, const int32_t* slot, const int32_t* xrow, int n_rows);
typedef int (*sce_wait_fn)(void* h);

typedef int (*sce_pf_init_fn)(void* h, int ctx, int max_tokens, int max_rows, int max_groups);
typedef int (*sce_pf_register_fn)(void* h, void* host, uint64_t bytes);
typedef int (*sce_pf_buffers_fn)(void* h, int ctx, int32_t** meta, uint16_t** x16, uint16_t** y16);
typedef int (*sce_pf_launch_fn)(void* h, int ctx, int tokens, int groups, int rows, const int32_t* meta, const uint16_t* x16, uint16_t* y16);
typedef int (*sce_pf_wait_fn)(void* h, int ctx, double* ms);
typedef int (*sce_pf_times_fn)(void* h, int ctx, double* h2d, double* kern, double* d2h);
/* prompt path (additive), contexts 0 and 1 (one per AMD stage, own stream each): meta = g_slot[groups], g_row0[groups+1],
   row_tok[rows]; x16 [tokens][H] fp16 in (tokens < 0: the previous call's rows, not sent again); y16 [rows][H] fp16 out =
   each row's unweighted expert FFN.  One launch per context at a time; the buffers of sce_pf_buffers (pinned; through the
   worker, its shared memory) must be used with the worker, and stay untouched until sce_pf_wait. */
SCE_API int sce_pf_init(void* h, int ctx, int max_tokens, int max_rows, int max_groups);
SCE_API int sce_pf_register(void* h, void* host, uint64_t bytes);
SCE_API int sce_pf_buffers(void* h, int ctx, int32_t** meta, uint16_t** x16, uint16_t** y16);
SCE_API int sce_pf_launch(void* h, int ctx, int tokens, int groups, int rows, const int32_t* meta, const uint16_t* x16, uint16_t* y16);
SCE_API int sce_pf_wait(void* h, int ctx, double* ms);
SCE_API int sce_pf_times(void* h, int ctx, double* h2d, double* kern, double* d2h);   /* the last call's spans, ms */
SCE_API int sce_abi_version(void);
SCE_API int sce_device_count(void);
SCE_API int sce_device_info(int dev, char* name, int name_len, uint64_t* free_bytes, uint64_t* total_bytes);
SCE_API int sce_probe(int dev, uint64_t bytes, double* h2d_gbs, double* d2h_gbs, double* rt_us);
SCE_API void* sce_open(int dev, const SceDesc* desc, int slots, int max_entries, int max_rows, char* err, int err_len);
SCE_API void sce_close(void* h);
SCE_API int sce_put(void* h, int slot, const void* blob);
/* Optional additive ABI v1 export: exact blob copy to host; only while idle. */
SCE_API int sce_get(void* h, int slot, void* blob);
/* One launch per handle at a time. Do not mutate x rows or cache before sce_wait. */
SCE_API float* sce_x_rows(void* h);
SCE_API float* sce_out_rows(void* h);
SCE_API int sce_launch(void* h, int n, const int32_t* slot, const int32_t* xrow, int n_rows);
SCE_API int sce_wait(void* h);
SCE_API int sce_poll(void* h);
#ifdef __cplusplus
}
#endif
#endif
