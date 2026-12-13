#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/lora.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/prefill/i8_gemm.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::gdn(const core::LayerView& v) {
    // ======================= GDN =======================
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    // qkv and z leave the product as BF16 rows (the int8 tensor cores' or, for native Q6_K blocks, the FP16 product's)
    if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T, {{"attn_qkv.weight", wqkv, m.qkv}, {"attn_gate.weight", wg, m.z}},
                    err, i8::Epilogue::StoreBF16))
        return false;
    {
        const int64_t l = v.layer();
        const auto lq = basalt::models::qwen4exp::lora::extra(l, "attn_qkv");
        const auto lz = basalt::models::qwen4exp::lora::extra(l, "attn_gate");
        if (lq.ok())
            basalt::models::qwen4exp::kernels::lora_add(
                m.mixed_h, basalt::models::qwen4exp::kernels::LoraIn::F16, lq.a, lq.b, m.qkv,
                basalt::models::qwen4exp::kernels::LoraOut::Bf16, T, N, g.ssm_conv_channels, lq.r, lq.scale,
                basalt::models::qwen4exp::lora::scratch("attn_qkv"), m.cs);
        if (lz.ok())
            basalt::models::qwen4exp::kernels::lora_add(
                m.mixed_h, basalt::models::qwen4exp::kernels::LoraIn::F16, lz.a, lz.b, m.z,
                basalt::models::qwen4exp::kernels::LoraOut::Bf16, T, N, g.ssm_value_dim, lz.r, lz.scale,
                basalt::models::qwen4exp::lora::scratch("attn_gate"), m.cs);
    }
    if (wa->i8 == nullptr && wb->i8 == nullptr && wa->kind == core::WeightKind::Bf16InF32 &&
        wb->kind == core::WeightKind::Bf16InF32 && wa->data && wb->data) {
        // alpha and beta over the same rows: one launch reads them once
        const Gemm::BF16Seg segs[2] = {{(const uint16_t*) wa->data, m.ab, wa->ne1 > 0 ? wa->ne1 : 1, 2 * HV},
                                       {(const uint16_t*) wb->data, m.ab + HV, wb->ne1 > 0 ? wb->ne1 : 1, 2 * HV}};
        m.gemm.bf16_multi(m.mixed_bf, segs, 2, T, wa->ne0);
    } else {
        if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
        if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
    }
    {
        const int64_t l = v.layer();
        const int64_t hv = g.ssm_v_heads;
        const auto la = basalt::models::qwen4exp::lora::extra(l, "ssm_alpha");
        const auto lb = basalt::models::qwen4exp::lora::extra(l, "ssm_beta");
        if (la.ok())
            basalt::models::qwen4exp::kernels::lora_add(
                m.mixed_h, basalt::models::qwen4exp::kernels::LoraIn::F16, la.a, la.b, m.ab,
                basalt::models::qwen4exp::kernels::LoraOut::F32, T, N, hv, la.r, la.scale,
                basalt::models::qwen4exp::lora::scratch("ssm_alpha"), m.cs, 2 * hv);
        if (lb.ok())
            basalt::models::qwen4exp::kernels::lora_add(
                m.mixed_h, basalt::models::qwen4exp::kernels::LoraIn::F16, lb.a, lb.b, m.ab + hv,
                basalt::models::qwen4exp::kernels::LoraOut::F32, T, N, hv, lb.r, lb.scale,
                basalt::models::qwen4exp::lora::scratch("ssm_beta"), m.cs, 2 * hv);
    }
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs, (int) HV);
    const basalt::kernels::GdnGate act = g.gdn_gate_silu ? basalt::kernels::GdnGate::Silu : basalt::kernels::GdnGate::Sigmoid;
    const int64_t K = HV * g.ssm_state_size;
    if (!g.native_dense) {
        // the norm writes ssm_out's int8 activations into the bound plane
        void* plane = m.gemm.i8_plane();
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV, (int8_t*) plane,
                            i8::plane_scales(plane, T, K));
        if (!dense_proj(m.gemm, false, v, nullptr, T, {{"ssm_out.weight", wo, m.bo}}, err, i8::Epilogue::StoreBF16))
            return false;
    } else {
        // native GGUF blocks: the norm's BF16 rows as the FP16 rows of the dequantized product
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, m.yn, nullptr, (int) HV, nullptr, nullptr);
        bf16_to_f16(m.yn, m.yn, T * K, m.cs);
        if (!dense_proj(m.gemm, true, v, m.yn, T, {{"ssm_out.weight", wo, m.bo}}, err, i8::Epilogue::StoreBF16))
            return false;
    }
    ++gdn_index;
    return true;
}

}  // namespace basalt::prefill
