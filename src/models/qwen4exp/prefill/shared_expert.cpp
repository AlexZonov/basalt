#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/lora.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::shared_expert(const core::LayerView& v, const core::WeightRef* wgi, const core::WeightRef* wsg,
                                              const core::WeightRef* wsu, const core::WeightRef* wsd, bool gate_done) {
    // the shared expert and its scalar gate
    if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T,
                    {{"ffn_gate_shexp.weight", wsg, m.sgate}, {"ffn_up_shexp.weight", wsu, m.sup}}, err, i8::Epilogue::StoreBF16))
        return false;
    {
        const int64_t l = v.layer();
        const auto lg = basalt::models::qwen4exp::lora::extra(l, "shexp_gate");
        const auto lu = basalt::models::qwen4exp::lora::extra(l, "shexp_up");
        if (lg.ok())
            basalt::models::qwen4exp::kernels::lora_add(
                m.mixed_h, basalt::models::qwen4exp::kernels::LoraIn::F16, lg.a, lg.b, m.sgate,
                basalt::models::qwen4exp::kernels::LoraOut::Bf16, T, N, g.n_ff, lg.r, lg.scale,
                basalt::models::qwen4exp::lora::scratch("shexp_gate"), m.cs);
        if (lu.ok())
            basalt::models::qwen4exp::kernels::lora_add(
                m.mixed_h, basalt::models::qwen4exp::kernels::LoraIn::F16, lu.a, lu.b, m.sup,
                basalt::models::qwen4exp::kernels::LoraOut::Bf16, T, N, g.n_ff, lu.r, lu.scale,
                basalt::models::qwen4exp::lora::scratch("shexp_up"), m.cs);
    }
    if (!g.native_dense) {
        // the SwiGLU straight into the down product's int8 activations
        swiglu_pair_i8(m.sgate, m.sup, m.gemm.i8_plane(), T, m.cs);
        if (!dense_proj(m.gemm, false, v, nullptr, T, {{"ffn_down_shexp.weight", wsd, m.shared}}, err, i8::Epilogue::StoreBF16))
            return false;
    } else {   // native GGUF blocks: the SwiGLU's FP16 rows (over the gate's) against the dequantized down
        swiglu_pair_f16(m.sgate, m.sup, m.sgate, T, SFF, m.cs);
        if (!dense_proj(m.gemm, true, v, m.sgate, T, {{"ffn_down_shexp.weight", wsd, m.shared}}, err, i8::Epilogue::StoreBF16))
            return false;
    }
    if (gate_done) return true;   // the router's launch computed the scalar gate
    if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
    return true;
}

}  // namespace basalt::prefill
