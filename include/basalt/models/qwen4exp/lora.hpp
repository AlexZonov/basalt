#pragma once
// Runtime LoRA adapters for Qwen4-35B-A3B: loaded once at start, applied to the projection's RESULT.
//
// Two kinds, both optional and independent:
//   --lora FILE       the ten full-attention layers' q/k/v/o (harness adapters: opencode, omp, dsh, pi)
//   --lora-head FILE  the output head (language adapters: Multilingual-Fix, Russian-Fix)
//
// Nothing is merged into the pack: an adapter's delta is far below the pack's quantization step, so it must
// be added to the f32 result of the projection (kernels/lora.cu) and cannot be baked into int8 rows.
//
// The matrices live in device memory beside the model (about 26 MiB for attention, 37 MiB for a rank-37 head)
// and are uploaded before any graph is captured: a capture only sees pointers and constants.
#include "basalt/models/qwen4exp/kernels/lora.hpp"

#include <cstdint>
#include <string>

namespace basalt::core {
struct ModelGeometry;
class WeightTable;
}  // namespace basalt::core

namespace basalt::models::qwen4exp::lora {

struct Mat {
    const float* a = nullptr;   ///< [rank][K] row-major, as PEFT stores lora_A
    const float* b = nullptr;   ///< [N][rank] row-major, as PEFT stores lora_B
    int64_t k = 0, n = 0, r = 0;
    float scale = 1.0f;         ///< lora_alpha / r
    bool ok() const { return a != nullptr && b != nullptr; }
};

/// `attention` and `head` are the two file paths (empty: that adapter is off). Called once, on the model's
/// device, after the weight table is placed and checked.
bool load(const std::string& attention, const std::string& head, const core::ModelGeometry& g,
          const core::WeightTable& wt, std::string& err);

bool on();        ///< an attention adapter is loaded
bool head_on();   ///< a head adapter is loaded

/// The adapter of one projection; `proj` is the pack's name: "attn_q", "attn_k", "attn_v", "attn_output".
Mat attention(int64_t layer, const char* proj);
/// A linear-attention or shared-expert projection: "attn_qkv", "attn_gate", "ssm_out", "ssm_alpha",
/// "ssm_beta", "shexp_gate", "shexp_up", "shexp_down".
Mat extra(int64_t layer, const char* proj);
/// The output head's adapter: K = the model's width, N = the vocabulary.
Mat head();

/// A device scratch of `rows * rank` floats per call, owned here (no allocation inside a captured graph).
/// One buffer per projection: the wide QSA path runs K and V on streams of their own.
float* scratch(const char* proj);
int64_t scratch_rows();

/// A shared-expert activation scratch: 320 rows of `n_ff` floats, for the down projection's LoRA input.
float* shared_act();

}  // namespace basalt::models::qwen4exp::lora
