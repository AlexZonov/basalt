#pragma once
// Runtime LoRA for a `.basalt` model: y[t][n] += scale * sum_i B[n][i] * (sum_k A[i][k] * x[t][k]).
//
// The pack holds its projections quantized (int8 rows, NVFP4 experts); an adapter's delta is 20-500x smaller
// than one quantization step, so it cannot be baked into the weights -- it has to be added to the projection's
// f32 RESULT at run time. That is what this file is: two matvecs of rank r (1..64) per projection, on f32
// weights of their own (about 26 MiB for the ten attention layers of Qwen4-35B-A3B).
//
// The row of a token is computed on its own and does not depend on how many rows the call has: a window of T
// rows must give the same bits as T calls of one row (the model's batch identity).
#include <cstdint>

namespace basalt::models::qwen4exp::kernels {

/// The element types a projection's activation and result actually have in the engine's paths: the verify
/// window and the prefill's f32 outputs are f32, the prefill's int8/FP16 path keeps its attention rows as
/// FP16 and its results as BF16.
enum class LoraIn : int { F32 = 0, F16 = 1, Bf16 = 2 };
enum class LoraOut : int { F32 = 0, Bf16 = 1 };

/// scratch: T * r floats of device memory, owned by the caller (no allocation here: this runs inside a
/// captured graph).
void lora_add(const void* x, LoraIn in, const float* a, const float* b, void* y, LoraOut out,
              int64_t T, int64_t K, int64_t N, int64_t r, float scale, float* scratch, void* stream,
              int64_t out_stride = 0);

/// The same for the output head, whose matrix is the vocabulary: logits[t][v] += scale * sum_i B[v][i] * t[t][i].
/// K is the model's width, N the head's `n_vocab`.
void lora_add_head(const float* h, const float* a, const float* b, float* logits,
                   int64_t T, int64_t K, int64_t N, int64_t r, float scale, float* scratch, void* stream);

}  // namespace basalt::models::qwen4exp::kernels
