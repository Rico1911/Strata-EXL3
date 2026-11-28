#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <utility>
namespace strata::core {
class ExpertSource;
bool exl3_cuda_tier_reserve(const char* dll, int device, int budget_mib, std::string& err);
bool exl3_cuda_tier_open(const char* dll, int device, int budget_mib,
                        int64_t layers, int64_t experts,
                        const std::vector<std::pair<int32_t,int32_t>>& ranked,
                        ExpertSource& source, std::string& err);
// The prompt path's NVIDIA share (STRATA_EXL3_CUDA_PF=1, opt-in): per AMD stage one context of the tier's worker with a
// shared block - meta, the chunk's fp16 MoE input rows, the unweighted fp16 output rows - and its own CUDA stream.
struct Exl3CudaPf { int32_t* meta = nullptr; uint16_t* x16 = nullptr; uint16_t* y16 = nullptr; int max_tokens = 0, max_rows = 0, max_groups = 0; };
bool exl3_cuda_pf_get(int ctx, Exl3CudaPf& out);           // false: off or not opened
int32_t exl3_cuda_tier_slot(int64_t layer, int32_t expert); // the tier's slot of (layer, expert), -1 if it does not hold it
bool exl3_cuda_pf_launch(int ctx, int tokens, int groups, int rows);   // tokens < 0: x16 of the previous call, not sent again
bool exl3_cuda_pf_wait(int ctx, double* ms);
// the last call of ctx: card H2D / kernels / D2H and the worker's own launch->done wall (ms; zeros if unknown)
void exl3_cuda_pf_times(int ctx, double& h2d, double& kern, double& d2h, double& worker);
}
