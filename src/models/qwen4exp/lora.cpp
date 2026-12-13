// src/models/qwen4exp/lora.cpp - reads PEFT safetensors adapters into device memory (see include/.../lora.hpp).
//
// The parser is the format's own: 8-byte little-endian header length, the JSON header, then the tensors at
// the offsets it names. `parse_json` (core/model_file.hpp) already reads the header's dialect, so what is
// left here is: pick the tensors we know how to apply, convert F32/F16/BF16 to f32, upload, and check every
// shape against the model's geometry - a mismatch is a start error, never a silently wrong GEMV later.
#include "basalt/models/qwen4exp/lora.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <vector>

namespace basalt::models::qwen4exp::lora {
namespace {

struct StTensor {
    std::string dtype;
    int64_t b0 = 0, b1 = 0;
    int64_t ne0 = 0, ne1 = 0;   // shape, as the file writes it (ne1 rows of ne0)
};

struct File {
    std::vector<char> bytes;
    std::map<std::string, StTensor> tensors;
};

std::map<std::string, Mat> g_attn;
std::map<std::string, Mat> g_extra;
Mat g_head;
std::map<std::string, float*> g_scratch;
float* g_shared_act = nullptr;
constexpr int64_t kScratchRows = 1 << 16;   // a prefill chunk can be 64K rows; the verify window is 2..64
constexpr int64_t kSharedRows = 320;        // shared_expert.cu's kSharedMultiRows
constexpr int64_t kMaxRank = 64;
const char* const kScratchKeys[] = {"attn_q", "attn_k", "attn_v", "attn_output",
                                    "attn_q.pf", "attn_k.pf", "attn_v.pf", "attn_output.pf",
                                    "attn_qkv", "attn_gate", "ssm_out", "ssm_alpha", "ssm_beta",
                                    "shexp_gate", "shexp_up", "shexp_down"};

std::string& dir_of(std::string& s) {
    const size_t p = s.find_last_of("\\/");
    if (p == std::string::npos) s.clear(); else s.resize(p);
    return s;
}

bool read_whole(const std::string& path, std::vector<char>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    if (n <= 0) { err = path + " is empty"; return false; }
    f.seekg(0, std::ios::beg);
    out.resize((size_t) n);
    if (!f.read(out.data(), n)) { err = "cannot read " + path; return false; }
    return true;
}

bool parse_header(File& f, const std::string& path, std::string& err) {
    if (f.bytes.size() < 10) { err = path + ": not a safetensors file"; return false; }
    uint64_t hlen = 0;
    std::memcpy(&hlen, f.bytes.data(), 8);
    if (hlen == 0 || hlen + 8 > f.bytes.size()) { err = path + ": a broken safetensors header"; return false; }
    core::Json j;
    if (!core::parse_json(f.bytes.data() + 8, (size_t) hlen, j, err)) return false;
    if (!j.is_object()) { err = path + ": the safetensors header is not an object"; return false; }
    for (const auto& kv : j.members) {
        if (kv.first == "__metadata__") continue;
        const core::Json* dtype = kv.second.get("dtype");
        const core::Json* shape = kv.second.get("shape");
        const core::Json* offs = kv.second.get("data_offsets");
        if (!dtype || !dtype->is_string() || !shape || !shape->is_array() || !offs || !offs->is_array() ||
            offs->items.size() != 2)
            continue;
        StTensor t;
        t.dtype = dtype->s;
        t.ne0 = shape->items.size() > 0 ? shape->items[0].i64() : 0;
        t.ne1 = shape->items.size() > 1 ? shape->items[1].i64() : 1;
        t.b0 = offs->items[0].i64();
        t.b1 = offs->items[1].i64();
        if (t.b0 < 0 || t.b1 <= t.b0 || 8 + (int64_t) hlen + t.b1 > (int64_t) f.bytes.size()) {
            err = path + ": tensor " + kv.first + " is outside the file";
            return false;
        }
        f.tensors[kv.first] = t;
    }
    if (f.tensors.empty()) { err = path + ": no tensors"; return false; }
    return true;
}

float half_to_float(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float v;
    if (e == 0) v = std::ldexp((float) m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp((float) (m | 0x400), (int) e - 25);
    return s ? -v : v;
}

float bf16_to_float(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}

std::vector<float> to_f32(const File& f, const StTensor& t, size_t header_end, std::string& err,
                          const std::string& name) {
    const int64_t n = t.ne0 * t.ne1;
    std::vector<float> out((size_t) n);
    const char* src = f.bytes.data() + header_end + t.b0;
    if (t.dtype == "F32") {
        std::memcpy(out.data(), src, (size_t) n * 4);
    } else if (t.dtype == "F16") {
        const uint16_t* s = (const uint16_t*) src;
        for (int64_t i = 0; i < n; ++i) out[(size_t) i] = half_to_float(s[i]);
    } else if (t.dtype == "BF16") {
        const uint16_t* s = (const uint16_t*) src;
        for (int64_t i = 0; i < n; ++i) out[(size_t) i] = bf16_to_float(s[i]);
    } else {
        err = name + ": dtype " + t.dtype + " is not supported (F32, F16 or BF16)";
        return {};
    }
    return out;
}

const float* upload(const std::vector<float>& host, std::string& err) {
    void* dev = nullptr;
    if (cudaMalloc(&dev, host.size() * sizeof(float)) != cudaSuccess) {
        err = std::string("lora: cudaMalloc failed: ") + cudaGetErrorString(cudaGetLastError());
        return nullptr;
    }
    if (cudaMemcpy(dev, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = std::string("lora: cudaMemcpy failed: ") + cudaGetErrorString(cudaGetLastError());
        cudaFree(dev);
        return nullptr;
    }
    return (const float*) dev;
}

// The file's own scaling, from adapter_config.json beside it; 1.0 when there is none.
float adapter_scale(const std::string& path, std::string& err) {
    std::string dir = path;
    dir_of(dir);
    const std::string cfg = dir.empty() ? "adapter_config.json" : dir + "/adapter_config.json";
    std::vector<char> bytes;
    std::string ignored;
    if (!read_whole(cfg, bytes, ignored)) return 1.0f;
    core::Json j;
    if (!core::parse_json(bytes.data(), bytes.size(), j, ignored)) return 1.0f;
    const core::Json* alpha = j.get("lora_alpha");
    const core::Json* r = j.get("r");
    if (!alpha || !r || r->num() <= 0) return 1.0f;
    return (float) (alpha->num() / r->num());
}

// "base_model.model.model.language_model.layers.11.self_attn.q_proj.lora_A.weight" -> (11, "attn_q", 'A')
bool split_attention_key(const std::string& key, int64_t& layer, std::string& proj, char& ab) {
    const size_t l = key.find("layers.");
    if (l == std::string::npos) return false;
    size_t p = l + 7;
    int64_t num = 0;
    const size_t digits = p;
    while (p < key.size() && key[p] >= '0' && key[p] <= '9') { num = num * 10 + (key[p] - '0'); ++p; }
    if (p == digits) return false;
    static const struct { const char* name; const char* pack; } kProj[] = {
        {"q_proj", "attn_q"}, {"k_proj", "attn_k"}, {"v_proj", "attn_v"}, {"o_proj", "attn_output"}};
    const size_t a = key.find(".lora_A.");
    const size_t b = key.find(".lora_B.");
    const size_t at = a != std::string::npos ? a : b;
    if (at == std::string::npos) return false;
    ab = a != std::string::npos ? 'A' : 'B';
    const std::string mid = key.substr(l, at - l);
    for (const auto& pr : kProj)
        if (mid.find(std::string(".") + pr.name) != std::string::npos) {
            layer = num;
            proj = pr.pack;
            return true;
        }
    return false;
}

// "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight" -> (0, "attn_qkv")
// "base_model.model.model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight"          -> (0, "shexp_gate")
bool split_extra_key(const std::string& key, int64_t& layer, std::string& proj) {
    const size_t l = key.find(".layers.");
    if (l == std::string::npos) return false;
    size_t p = l + 8;
    int64_t num = 0;
    const size_t digits = p;
    while (p < key.size() && key[p] >= '0' && key[p] <= '9') { num = num * 10 + (key[p] - '0'); ++p; }
    if (p == digits) return false;
    auto has = [&](const char* s) { return key.find(s) != std::string::npos; };
    if (has(".linear_attn.in_proj_qkv.")) proj = "attn_qkv";
    else if (has(".linear_attn.in_proj_z.")) proj = "attn_gate";
    else if (has(".linear_attn.in_proj_a.")) proj = "ssm_alpha";
    else if (has(".linear_attn.in_proj_b.")) proj = "ssm_beta";
    else if (has(".linear_attn.out_proj.")) proj = "ssm_out";
    else if (has(".mlp.shared_expert.gate_proj.")) proj = "shexp_gate";
    else if (has(".mlp.shared_expert.up_proj.")) proj = "shexp_up";
    else if (has(".mlp.shared_expert.down_proj.")) proj = "shexp_down";
    else return false;
    layer = num;
    return true;
}

bool load_attention(const std::string& path, const core::ModelGeometry& g, std::string& err) {
    File f;
    if (!read_whole(path, f.bytes, err) || !parse_header(f, path, err)) return false;
    const float scale = adapter_scale(path, err);
    uint64_t hlen = 0;
    std::memcpy(&hlen, f.bytes.data(), 8);
    const size_t header_end = 8 + (size_t) hlen;
    struct Pair { bool has_a = false, has_b = false; std::vector<float> a, b; int64_t r = 0; };
    std::map<std::pair<int64_t, std::string>, Pair> pairs, extras;
    for (const auto& kv : f.tensors) {
        int64_t layer = 0;
        std::string proj;
        char ab = 0;
        const bool attn = split_attention_key(kv.first, layer, proj, ab);
        if (!attn) {
            if (!split_extra_key(kv.first, layer, proj)) continue;
            if (kv.first.find(".lora_A.") != std::string::npos) ab = 'A';
            else if (kv.first.find(".lora_B.") != std::string::npos) ab = 'B';
            else continue;
        }
        if (ab != 'A' && ab != 'B') continue;
        Pair& p = attn ? pairs[{layer, proj}] : extras[{layer, proj}];
        std::vector<float> v = to_f32(f, kv.second, header_end, err, kv.first);
        if (v.empty()) return false;
        if (ab == 'A') { p.a = std::move(v); p.has_a = true; p.r = kv.second.ne0; }
        else { p.b = std::move(v); p.has_b = true; p.r = kv.second.ne1; }
    }
    if (pairs.empty() && extras.empty()) {
        err = path + ": no self_attn q/k/v/o or linear-attn/shared-expert LoRA tensors";
        return false;
    }
    for (auto& kv : pairs) {
        const int64_t layer = kv.first.first;
        const std::string& proj = kv.first.second;
        Pair& p = kv.second;
        if (!p.has_a || !p.has_b) { err = path + ": layer " + std::to_string(layer) + " " + proj + ": only one of A/B"; return false; }
        Mat m;
        m.r = p.r;
        m.scale = scale;
        if (proj == "attn_q") { m.k = g.n_embd; m.n = 2 * g.n_head * g.head_dim; }
        else if (proj == "attn_k" || proj == "attn_v") { m.k = g.n_embd; m.n = g.n_head_kv * g.head_dim; }
        else { m.k = g.n_head * g.head_dim; m.n = g.n_embd; }
        if (m.r <= 0 || m.r > kMaxRank || (int64_t) p.a.size() != m.r * m.k || (int64_t) p.b.size() != m.n * m.r) {
            err = path + ": layer " + std::to_string(layer) + " " + proj + ": the adapter does not match this model (" +
                  std::to_string(p.r) + " x " + std::to_string(m.k) + "/" + std::to_string(m.n) + ")";
            return false;
        }
        m.a = upload(p.a, err);
        if (!m.a) return false;
        m.b = upload(p.b, err);
        if (!m.b) return false;
        g_attn[std::to_string(layer) + ":" + proj] = m;
    }
    for (auto& kv : extras) {
        const int64_t layer = kv.first.first;
        const std::string& proj = kv.first.second;
        Pair& p = kv.second;
        if (!p.has_a || !p.has_b) { err = path + ": layer " + std::to_string(layer) + " " + proj + ": only one of A/B"; return false; }
        Mat m;
        m.r = p.r;
        m.scale = scale;
        if (proj == "attn_qkv") { m.k = g.n_embd; m.n = g.ssm_conv_channels; }
        else if (proj == "attn_gate") { m.k = g.n_embd; m.n = g.ssm_value_dim; }
        else if (proj == "ssm_alpha" || proj == "ssm_beta") { m.k = g.n_embd; m.n = g.ssm_v_heads; }
        else if (proj == "ssm_out") { m.k = g.ssm_value_dim; m.n = g.n_embd; }
        else if (proj == "shexp_gate" || proj == "shexp_up") { m.k = g.n_embd; m.n = g.n_ff; }
        else if (proj == "shexp_down") { m.k = g.n_ff; m.n = g.n_embd; }
        else continue;
        if (m.r <= 0 || m.r > kMaxRank || (int64_t) p.a.size() != m.r * m.k || (int64_t) p.b.size() != m.n * m.r) {
            err = path + ": layer " + std::to_string(layer) + " " + proj + ": the adapter does not match this model (" +
                  std::to_string(p.r) + " x " + std::to_string(m.k) + "/" + std::to_string(m.n) + ")";
            return false;
        }
        m.a = upload(p.a, err);
        if (!m.a) return false;
        m.b = upload(p.b, err);
        if (!m.b) return false;
        g_extra[std::to_string(layer) + ":" + proj] = m;
    }
    return true;
}

bool load_head(const std::string& path, const core::ModelGeometry& g, int64_t n_vocab, std::string& err) {    File f;
    if (!read_whole(path, f.bytes, err) || !parse_header(f, path, err)) return false;
    const float scale = adapter_scale(path, err);
    uint64_t hlen = 0;
    std::memcpy(&hlen, f.bytes.data(), 8);
    const size_t header_end = 8 + (size_t) hlen;
    const StTensor* a = nullptr;
    const StTensor* b = nullptr;
    std::string an, bn;
    for (const auto& kv : f.tensors) {
        if (kv.first.find("lora_A.") != std::string::npos) { a = &kv.second; an = kv.first; }
        if (kv.first.find("lora_B.") != std::string::npos) { b = &kv.second; bn = kv.first; }
    }
    if (!a || !b) { err = path + ": no lora_A/lora_B pair for the head"; return false; }
    const int64_t r = a->ne0;
    if (r <= 0 || r > kMaxRank || a->ne1 != g.n_embd || b->ne0 != n_vocab || b->ne1 != r) {
        err = path + ": the head adapter does not match this model (" + std::to_string(a->ne0) + " x " +
              std::to_string(a->ne1) + ", vocab " + std::to_string(b->ne0) + " vs " + std::to_string(n_vocab) + ")";
        return false;
    }
    std::vector<float> ha = to_f32(f, *a, header_end, err, an);
    if (ha.empty()) return false;
    std::vector<float> hb = to_f32(f, *b, header_end, err, bn);
    if (hb.empty()) return false;
    g_head.r = r;
    g_head.k = g.n_embd;
    g_head.n = n_vocab;
    g_head.scale = scale;
    g_head.a = upload(ha, err);
    if (!g_head.a) return false;
    g_head.b = upload(hb, err);
    if (!g_head.b) return false;
    return true;
}

// ---- GGUF adapters (llama.cpp's format: `adapter.lora.alpha` and `<tensor>.weight.lora_a/.lora_b`) ----

bool file_is_gguf(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    char m[4] = {};
    return f.read(m, 4) && std::memcmp(m, "GGUF", 4) == 0;
}

bool gguf_to_f32(const GgufFile& f, const basalt::TensorInfo& t, std::vector<float>& out, std::string& err) {
    const uint64_t n = t.elements();
    out.resize((size_t) n);
    const uint8_t* src = f.tensor_data(t);
    if (t.type == 0) {   // F32
        std::memcpy(out.data(), src, (size_t) n * 4);
    } else if (t.type == 1) {   // F16
        const uint16_t* s = (const uint16_t*) src;
        for (uint64_t i = 0; i < n; ++i) out[(size_t) i] = half_to_float(s[i]);
    } else if (t.type == 30) {   // BF16
        const uint16_t* s = (const uint16_t*) src;
        for (uint64_t i = 0; i < n; ++i) out[(size_t) i] = bf16_to_float(s[i]);
    } else {
        err = "lora: " + t.name + ": GGUF type " + std::to_string(t.type) + " is not F32, F16 or BF16";
        return false;
    }
    return true;
}

bool load_gguf(const std::string& path, const core::ModelGeometry& g, int64_t n_vocab, std::string& err) {
    std::unique_ptr<GgufFile> f;
    try {
        f.reset(new GgufFile(path));
    } catch (const std::exception& e) {
        err = path + ": " + e.what();
        return false;
    }
    float alpha = 1.0f;
    const auto meta = f->metadata().find("adapter.lora.alpha");
    if (meta != f->metadata().end()) alpha = (float) meta->second.num();

    struct Pair {
        std::vector<float> a, b;
        int64_t in = 0, out = 0, r = 0;
        bool has_a = false, has_b = false;
    };
    std::map<std::string, Pair> attn;
    Pair head;
    for (const basalt::TensorInfo& t : f->tensors()) {
        const bool is_a = t.name.size() > 7 && t.name.compare(t.name.size() - 7, 7, ".lora_a") == 0;
        const bool is_b = t.name.size() > 7 && t.name.compare(t.name.size() - 7, 7, ".lora_b") == 0;
        if (!is_a && !is_b) continue;
        const std::string base = t.name.substr(0, t.name.size() - 7);
        std::vector<float> v;
        if (!gguf_to_f32(*f, t, v, err)) return false;
        Pair* p = nullptr;
        if (base == "output.weight") {
            p = &head;
        } else {
            if (base.rfind("blk.", 0) != 0) continue;
            const int64_t layer = std::atoll(base.c_str() + 4);
            std::string proj;
            if (base.find(".attn_q.weight") != std::string::npos) proj = "attn_q";
            else if (base.find(".attn_k.weight") != std::string::npos) proj = "attn_k";
            else if (base.find(".attn_v.weight") != std::string::npos) proj = "attn_v";
            else if (base.find(".attn_output.weight") != std::string::npos) proj = "attn_output";
            else continue;
            p = &attn[std::to_string(layer) + ":" + proj];
        }
        if (is_a) {
            p->a = std::move(v);
            p->has_a = true;
            p->in = (int64_t) t.shape[0];
            p->r = (int64_t) t.shape[1];
        } else {
            p->b = std::move(v);
            p->has_b = true;
            p->r = (int64_t) t.shape[0];
            p->out = (int64_t) t.shape[1];
        }
    }
    for (auto& kv : attn) {
        Pair& p = kv.second;
        if (!p.has_a || !p.has_b) continue;
        Mat m;
        m.r = p.r;
        m.k = p.in;
        m.n = p.out;
        if (m.r <= 0 || m.r > kMaxRank || (int64_t) p.a.size() != m.r * m.k || (int64_t) p.b.size() != m.n * m.r) {
            err = path + ": " + kv.first + ": the shapes do not match this model";
            return false;
        }
        m.scale = alpha / (float) m.r;
        m.a = upload(p.a, err);
        if (!m.a) return false;
        m.b = upload(p.b, err);
        if (!m.b) return false;
        g_attn[kv.first] = m;
    }
    if (head.has_a || head.has_b) {
        if (!head.has_a || !head.has_b) { err = path + ": the head pair is incomplete"; return false; }
        Mat m;
        m.r = head.r;
        m.k = head.in;
        m.n = head.out;
        if (m.r <= 0 || m.r > kMaxRank || m.k != g.n_embd || m.n != n_vocab ||
            (int64_t) head.a.size() != m.r * m.k || (int64_t) head.b.size() != m.n * m.r) {
            err = path + ": the head adapter does not match this model";
            return false;
        }
        m.scale = alpha / (float) m.r;
        m.a = upload(head.a, err);
        if (!m.a) return false;
        m.b = upload(head.b, err);
        if (!m.b) return false;
        g_head = m;
    }
    if (attn.empty() && !g_head.b) { err = path + ": no attention or head LoRA tensors"; return false; }
    return true;
}

}  // namespace

bool load(const std::string& attention, const std::string& head, const core::ModelGeometry& g,
          const core::WeightTable& wt, std::string& err) {
    if (attention.empty() && head.empty()) return true;
    const core::WeightRef* wo = wt.find("output.weight");
    const int64_t n_vocab = wo ? wo->ne1 : 0;
    if (!attention.empty()) {
        if (file_is_gguf(attention)) {
            if (!load_gguf(attention, g, n_vocab, err)) return false;
        } else if (!load_attention(attention, g, err)) {
            return false;
        }
    }
    if (!head.empty()) {
        if (n_vocab <= 0) { err = "lora: no output.weight to size the head by"; return false; }
        if (file_is_gguf(head)) {
            if (!load_gguf(head, g, n_vocab, err)) return false;
        } else if (!load_head(head, g, n_vocab, err)) {
            return false;
        }
    }
    for (const char* key : kScratchKeys) {
        if (cudaMalloc(&g_scratch[key], (size_t) kScratchRows * kMaxRank * sizeof(float)) != cudaSuccess) {
            err = std::string("lora: cudaMalloc for the scratch failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (!g_extra.empty() && cudaMalloc(&g_shared_act, (size_t) kSharedRows * (size_t) g.n_ff * sizeof(float)) != cudaSuccess) {
        err = std::string("lora: cudaMalloc for the shared-expert activation failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }    const float first = g_attn.empty() ? (g_extra.empty() ? 0.0f : g_extra.begin()->second.scale) : g_attn.begin()->second.scale;
    basalt::log::info("basalt generate", "lora: %zu attention projections, %zu linear/shared projections%s%s, scale %g",
                      g_attn.size(), g_extra.size(), g_head.b ? ", the head" : "",
                      attention.empty() ? "" : (", " + attention).c_str(), first);
    return true;
}

bool on() { return !g_attn.empty() || !g_extra.empty(); }
bool head_on() { return g_head.b != nullptr; }

Mat attention(int64_t layer, const char* proj) {
    if (g_attn.empty()) return {};
    const auto it = g_attn.find(std::to_string(layer) + ":" + proj);
    return it == g_attn.end() ? Mat{} : it->second;
}

Mat extra(int64_t layer, const char* proj) {
    if (g_extra.empty()) return {};
    const auto it = g_extra.find(std::to_string(layer) + ":" + proj);
    return it == g_extra.end() ? Mat{} : it->second;
}

Mat head() { return g_head; }
float* scratch(const char* proj) {
    const auto it = g_scratch.find(proj);
    return it == g_scratch.end() ? g_scratch["attn_output"] : it->second;
}
int64_t scratch_rows() { return kScratchRows; }
float* shared_act() { return g_shared_act; }

}  // namespace basalt::models::qwen4exp::lora
