// src/models/qwen4exp/kernels/lora.cu - the two matvecs of a runtime LoRA (see kernels/lora.hpp).
//
// A LoRA is W + scale * B A: the engine keeps W quantized, so only the low-rank term is computed here, in
// f32, and added to the projection's result. Its delta is far below the pack's quantization step, which is
// why it cannot be merged into the weights and has to be added to the RESULT instead.
//
// Row independence matters: a window of T rows must produce exactly the rows T single-row calls would
// (the model's batch identity, tools/batch_identity.py). Nothing here reads across rows, and the reduction
// order over the rank is the shared-memory sum of eight warp partials, which does not depend on T, on the
// row index or on the block size.
#include "basalt/models/qwen4exp/kernels/lora.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::models::qwen4exp::kernels {
namespace {

constexpr int kMaxRank = 64;
constexpr int kThreads = 256;

__device__ __forceinline__ float load_typed(const void* p, int type, int64_t i) {
    switch (type) {
    case (int) LoraIn::F16: return __half2float(((const __half*) p)[i]);
    case (int) LoraIn::Bf16: return __bfloat162float(((const __nv_bfloat16*) p)[i]);
    default: return ((const float*) p)[i];
    }
}

__device__ __forceinline__ float load_out(const void* p, int type, int64_t i) {
    if (type == (int) LoraOut::Bf16) return __bfloat162float(((const __nv_bfloat16*) p)[i]);
    return ((const float*) p)[i];
}

__device__ __forceinline__ void store_typed(void* p, int type, int64_t i, float v) {
    if (type == (int) LoraOut::Bf16)
        ((__nv_bfloat16*) p)[i] = __float2bfloat16_rn(v);
    else
        ((float*) p)[i] = v;
}

// t[row][j] = sum_k A[j][k] * x[row][k]. One block per row; A is [rank][K] row-major, as PEFT stores lora_A.
__global__ void lora_down(const void* x, int in_type, const float* __restrict__ a, float* __restrict__ t,
                          int64_t K, int r) {
    const int row = blockIdx.x;
    float acc[kMaxRank];
    for (int j = 0; j < r; ++j) acc[j] = 0.0f;
    const int64_t base = (int64_t) row * K;
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
        const float xv = load_typed(x, in_type, base + k);
        for (int j = 0; j < r; ++j) acc[j] = fmaf(a[(int64_t) j * K + k], xv, acc[j]);
    }
    for (int off = 16; off > 0; off >>= 1)
        for (int j = 0; j < r; ++j) acc[j] += __shfl_down_sync(0xffffffffu, acc[j], off);
    __shared__ float sm[8 * kMaxRank];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0)
        for (int j = 0; j < r; ++j) sm[warp * kMaxRank + j] = acc[j];
    __syncthreads();
    if (threadIdx.x < r) {
        float s = 0.0f;
        for (int w = 0; w < kThreads / 32; ++w) s += sm[w * kMaxRank + threadIdx.x];
        t[(int64_t) row * r + threadIdx.x] = s;
    }
}

// y[row][n] += scale * sum_i B[n][i] * t[row][i]. B is [N][rank] row-major, as PEFT stores lora_B.
__global__ void lora_up(const float* __restrict__ t, const float* __restrict__ b, void* y, int out_type,
                        int64_t N, int r, float scale, int64_t stride) {
    const int row = blockIdx.x;
    const int64_t n = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const float* bn = b + n * r;
    const float* tn = t + (int64_t) row * r;
    float s = 0.0f;
    for (int i = 0; i < r; ++i) s = fmaf(bn[i], tn[i], s);
    const int64_t at = (int64_t) row * stride + n;
    store_typed(y, out_type, at, load_out(y, out_type, at) + scale * s);
}

}  // namespace

void lora_add(const void* x, LoraIn in, const float* a, const float* b, void* y, LoraOut out, int64_t T,
              int64_t K, int64_t N, int64_t r, float scale, float* scratch, void* stream, int64_t out_stride) {
    if (T <= 0 || K <= 0 || N <= 0 || r <= 0 || r > kMaxRank || scratch == nullptr) return;
    cudaStream_t s = (cudaStream_t) stream;
    lora_down<<<(int) T, kThreads, 0, s>>>(x, (int) in, a, scratch, K, (int) r);
    // grid.x is the token row (up to 2^31) and grid.y the vocabulary chunk: a 64K-row prompt is one launch
    const dim3 grid((unsigned) T, (unsigned) ((N + kThreads - 1) / kThreads));
    const int64_t stride = out_stride > 0 ? out_stride : N;
    switch (out) {
    case LoraOut::Bf16: lora_up<<<grid, kThreads, 0, s>>>(scratch, b, y, (int) LoraOut::Bf16, N, (int) r, scale, stride); break;
    default: lora_up<<<grid, kThreads, 0, s>>>(scratch, b, y, (int) LoraOut::F32, N, (int) r, scale, stride); break;
    }
}

void lora_add_head(const float* h, const float* a, const float* b, float* logits, int64_t T, int64_t K,
                   int64_t N, int64_t r, float scale, float* scratch, void* stream) {
    lora_add(h, LoraIn::F32, a, b, logits, LoraOut::F32, T, K, N, r, scale, scratch, stream);
}

}  // namespace basalt::models::qwen4exp::kernels
