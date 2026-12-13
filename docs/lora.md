# Runtime LoRA adapters

Basalt runs a `.basalt` pack as it is built: attention projections are int8 rows with one f32 scale per row,
routed experts are NVFP4. An adapter's delta is 20–50× smaller than one int8 step, so merging it into the
weights turns it into quantization noise (measured: cosine between the intended delta and what survives the
int8 grid is 0.00 for a rank-32 adapter). The only form that keeps the adapter is to add its low-rank term to
the projection's **f32 result** at run time — `y += scale · B (A x)`, `scale = lora_alpha / r`.

This fork adds exactly that, in two independent hooks:

| Flag | Weights | What it is for |
| --- | --- | --- |
| `--lora FILE` | `attn_q`, `attn_k`, `attn_v`, `attn_output` of the ten full-attention layers | harness adapters that make the model behave inside an agent loop (fewer tool calls and output tokens) |
| `--lora-head FILE` | the output head (`lm_head`) | language adapters: stray CJK, Latin inside Cyrillic words, code-switching |

Both take a PEFT `adapter_model.safetensors` (F32, F16 or BF16) and read `adapter_config.json` beside it for
`lora_alpha / r`. llama.cpp GGUF adapters load too (`adapter.lora.alpha`, `<tensor>.weight.lora_a/.lora_b`,
F32/F16/BF16) — the rank-1 Russian fix and the f16 Qwen4 harness LoRAs need no conversion. The pack is never
modified: `dense_i8`, `experts`, `mtp`, `dflash2`, `vision` and the tokenizer stay byte for byte.

## What the engine does

- The matrices (rank 1–64) are uploaded once at start, beside the weights. A rank-32 attention adapter of
  Qwen4-35B-A3B is about 26 MiB; a rank-37 head adapter is about 37 MiB.
- `src/models/qwen4exp/kernels/lora.cu` adds the term to the result of a projection in f32, with an add
  epilogue for f32 and BF16 rows. Rows are computed independently of the window width, so a window of T rows
  gives the same bits as T single-row calls (the model's batch identity).
- The term is applied after the projection and before whatever reads it: the K/V norm and append, the q/gate
  split, the gate merge, the head's sample.
- With `--lora-head` the head's row-list optimizations (exact top entries, the rest bounded) are disabled: the
  adapter can promote a row the list would have skipped, so the plain whole-vocabulary forms run.
- With no flag the branch launches nothing: the build is inert and every parity/identity gate is untouched.
- One GPU only (a layer split is refused at start).

## Use

```sh
basalt serve --config basalt_config.json
```

with a model entry that carries the flags:

```json
{
  "model": "../models/Qwen4-35B-A3B-abliterated-NVFP4.basalt",
  "alias": "qwen4-abl",
  "lora": "E:/basalt/loras/opencode/adapter_model.safetensors",
  "lora-head": "E:/basalt/loras/multilingual-fix/adapter_model.safetensors"
}
```

`--lora` and `--lora-head` are engine flags, so they also work on the command line; the server passes the
config keys through unchanged.

## Adapters this was built for

- `harness-hub/Qwen4-35B-A3B-opencode-adapted-xhigh-preview` — RL in OpenCode 2.2.7; fewer output tokens at
  `xhigh`, measured costs included on its card.
- `harness-hub/Qwen4-35B-A3B-omp-adapted-xhigh-preview`, `...-dsh-...`, `...-pi-...` — the same shape (rank
  32, `q/k/v/o`), so they are drop-in for `--lora`, but they were trained in other harnesses.
- `wolfiesch/Qwen4-35B-A3B-omp-v3-lora` — also touches the GDN and shared-expert projections, which this
  fork does not apply; a second hook would be needed.
- `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` (rank 37, `lm_head`) and
  `0xHgageface/Qwen4-35B-A3B-Russian-Fix-LoRA` (rank 1, `lm_head`; GGUF only, a reader is not included).

## Notes

- The adapter was trained on the stock checkpoint. On an abliterated pack the effect is measured, not assumed.
- A rank-1 language adapter and a rank-32 harness adapter can run together: they touch different weights.
- `script-filter` still applies on top; `ban-cjk` and an adapter are complementary, not alternatives.

## Checks run on the Qwen4-35B-A3B abliterated NVFP4 pack (2026-12-13)

- A zeroed adapter (`lora_A = 0`) reproduces the stock output **bit for bit**, in decode and in the prompt path —
  the branch is inert unless a delta is really there.
- The same adapter at `lora_alpha / r = 20` changes a long greedy answer: the term is applied, not just loaded.
- The kernel matches a double-precision reference to 2e-7 and a T-row window equals T single-row calls bit for bit.
- `langleak-bench --tier quick` at temperature 0.7 was noise; at **greedy** the Multilingual-Fix head (r=37) cuts the
  foreign-script hits 31→24, foreign words 44→35 and the thread rule 45→35 out of 90 answers, reproducibly across
  two restarts, controls kept. Russian-Fix (r=1, GGUF) was worse than stock at temperature 0.7 and is not used.
  Basalt's greedy is not bit-deterministic across restarts (two stock runs differ in 111 of 121 answers), so only
  the aggregate counts are comparable; a scale-100 build of the head proves the wiring changes the logits.
- Real OpenCode, three tasks with tests, 3 × 3 runs per arm, tokens from the engine's `/metrics`:
  attention-only at the default effort 16,232 output tokens against 14,267 stock; at reasoning effort `xhigh`
  (the effort the adapter was trained at) **24,150 against 32,071 (−25 %)**, decode 146 s against 198 s, all
  tests green. Use `#xhigh` with `--lora`, or the adapter does not pay for itself.
