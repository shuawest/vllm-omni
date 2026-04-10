# 01 — Moshi / PersonaPlex architecture

> **⚠ Corrections (2026-04) — see [`12-dgxe-findings.md`](12-dgxe-findings.md).**
> Several assumptions in this doc were invalidated by direct inspection of
> `nvidia/personaplex-7b-v1` on `dgxe`. Specifically:
>
> - **`dep_q = 16`, not 8.** PersonaPlex is a true dual-stream model: 8
>   Moshi-audio codebooks + 8 user-audio codebooks, both predicted every
>   frame. `n_q = 16`, total channels per frame = 17 (1 text + 16 audio).
> - **No HuggingFace `transformers.MoshiForConditionalGeneration` path.**
>   PersonaPlex ships a minimal `config.json` (`{"model_type":
>   "personaplex", "version": "7b-v1"}`) and Kyutai-native safetensor keys.
>   The "HuggingFace transformers support" section at the bottom of this doc
>   is obsolete for PersonaPlex — it only applied to `kyutai/moshiko-*`.
> - **Mimi weights live in a separate file**
>   (`tokenizer-*.safetensors`), not under `audio_encoder.*` in the main
>   checkpoint.
>
> The rest of this document is kept as original design intent for reference.
> When in doubt, `12-dgxe-findings.md` is authoritative.

## Overview

PersonaPlex-7B-v1 is an NVIDIA-trained checkpoint of the Kyutai Moshi
architecture. The model card confirms: *"PersonaPlex is based on the Moshi
architecture and weights"*, with the base being
[`kyutai/moshiko-pytorch-bf16`](https://huggingface.co/kyutai/moshiko-pytorch-bf16).
NVIDIA added role/voice control and retrained on the Fisher English corpus; the
architecture itself is unchanged.

Moshi decomposes speech-to-speech generation into three cooperating components:

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                            Moshi / PersonaPlex                               │
│                                                                              │
│  user_waveform ──► Mimi.encode ──► user_audio_codes (K codebooks × T frames) │
│                                         │                                    │
│                                         ▼                                    │
│  text_history ──► Helium (7B main decoder) ──► text_logits + temporal_ctx   │
│                                         │                                    │
│                                         ▼                                    │
│  temporal_ctx ──► Depth decoder (AR over codebooks) ──► moshi_audio_codes   │
│                                         │                                    │
│                                         ▼                                    │
│              Mimi.decode ◄──────── moshi_audio_codes                        │
│                   │                                                          │
│                   ▼                                                          │
│             moshi_waveform (24 kHz)                                          │
└──────────────────────────────────────────────────────────────────────────────┘
```

## Components

### 1. Mimi (neural audio codec)

- Residual-VQ autoencoder from Kyutai, available in HF as `MimiModel`.
- **Sample rate:** 24 kHz, mono.
- **Frame rate:** 12.5 Hz (80 ms per frame).
- **Codebooks (`n_q`):** 16 total quantizers; first is a semantic token distilled
  from a self-supervised representation, remaining 15 are acoustic.
- **Codebook size:** 2048 entries.
- **Effective bitrate:** 1.1 kbps.
- **Role in Moshi:** encode user + Moshi audio to discrete codes and decode
  generated codes back to waveform. In a turn-based MVP we only call
  `Mimi.encode` once per user turn (for the listen stream) and `Mimi.decode` once
  per response (for the generated Moshi stream).

### 2. Helium / main decoder (Moshi's "7B" block)

- Large temporal transformer. In the Kyutai reference, hidden size 4096, 32
  layers, 32 heads — roughly a Llama/Gemma-class 7B.
- In HF transformers this is `MoshiForCausalLM`; when wrapped with the audio head
  and depth decoder it is `MoshiForConditionalGeneration`.
- Inputs per frame: combined embedding of text token + up to `dep_q` Moshi audio
  codebook tokens + up to `dep_q` user audio codebook tokens, all summed /
  concatenated according to Moshi's embedding recipe.
- Outputs per frame: `text_logits` **and** the last hidden state of the main
  decoder, called `temporal_context` in the paper. This temporal context is the
  critical handoff: the depth decoder reads it to emit acoustic tokens.
- This maps directly onto vLLM-Omni's AR module (`GPUARModelRunner`). It is a
  standard paged-KV autoregressive LLM, just with a wider embedding.

### 3. Depth decoder (Depformer)

- Much smaller transformer (Kyutai reference: d=1024, 6 layers, 16 heads).
- **It generates along the codebook dimension, not time.** For each time frame,
  it runs an inner AR loop of length `dep_q = 8`, conditioned on the
  `temporal_context` from Helium and on the text token just sampled by Helium.
- Per-codebook weights: each of the 8 depth positions has its own embedding and
  linear head. This is why `MoshiDepthDecoder` has per-timestamp linear layers.
- Output: a block of 8 audio codebook IDs per frame — one row of the codec matrix.
- This is the trickiest part to fit into vLLM-Omni. The depth decoder is
  autoregressive but over a fixed short sequence length (`dep_q == 8`). We have
  two implementation options, discussed in `02-vllm-omni-mapping.md`.

## The "3 streams, 17 channels per frame" structure

At any given frame, the model is effectively predicting:

- 1 text token (inner monologue)
- 8 Moshi audio codebook tokens (`dep_q`)
- 8 user audio codebook tokens (only used during training / full-duplex; during
  turn-based generation the user codebooks are fixed to silence/zeros)

That is the "17 channels" the moshi.cpp community refers to. Phase 1 of this
plan only **samples** the first 9 (text + 8 Moshi). The user stream is not
sampled; it is fed as a zero tensor during Moshi's turn, matching the HF
inference example in the transformers docs.

## Key numeric configuration (reference values)

These are from the Kyutai `loaders.py` defaults. PersonaPlex's `config.json`
should be the authoritative source at load time; we verify both match before
shipping.

| Field                         | Value            |
| ----------------------------- | ---------------- |
| main decoder `hidden_size`    | 4096             |
| main decoder `num_hidden_layers` | 32            |
| main decoder `num_attention_heads` | 32          |
| depth decoder `hidden_size`   | 1024             |
| depth decoder `num_hidden_layers` | 6            |
| depth decoder `num_heads`     | 16               |
| `dep_q` (audio tokens per frame) | 8             |
| Mimi `n_q` (total RVQ codebooks) | 16            |
| Mimi `codebook_size`          | 2048             |
| Mimi `sampling_rate`          | 24000            |
| Mimi `frame_rate`             | 12.5             |

## HuggingFace transformers support

Good news: the Moshi architecture is already in mainline `transformers`
(contributed by ylacombe). Classes we rely on:

- `transformers.MoshiConfig`
- `transformers.MoshiForCausalLM` — the Helium 7B main decoder alone.
- `transformers.MoshiForConditionalGeneration` — Helium + audio head + depth
  decoder + Mimi, with a `.generate()` that does the whole loop in native PyTorch.
- `transformers.models.moshi.modeling_moshi.MoshiDepthDecoder` — exposed inside
  the module, not at top level.
- `transformers.MimiModel` — standalone neural codec.

This means we do **not** need to vendor Kyutai's Python code or use
`trust_remote_code` for PersonaPlex. The model card says PersonaPlex ships
standard Moshi-shaped checkpoints, so `config.json` should have
`"model_type": "moshi"` (to verify during dgxe integration) and load with these
classes directly.

If PersonaPlex turns out to ship with `"architectures": ["PersonaPlexForConditionalGeneration"]`
instead — a possibility, since NVIDIA sometimes re-names — we handle it with a
`WeightsMapper` and registry alias, exactly the way `Qwen3TTSForConditionalGeneration`
aliases to `Qwen3TTSTalkerForConditionalGeneration`.

## References

- Moshi paper: https://kyutai.org/Moshi.pdf
- Kyutai Moshi repo: https://github.com/kyutai-labs/moshi
- HF Moshi docs: https://huggingface.co/docs/transformers/en/model_doc/moshi
- HF Mimi docs: https://huggingface.co/docs/transformers/en/model_doc/mimi
- PersonaPlex model card: https://huggingface.co/nvidia/personaplex-7b-v1
- PersonaPlex repo: https://github.com/NVIDIA/personaplex
