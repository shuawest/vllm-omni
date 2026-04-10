# PersonaPlex Support for vLLM-Omni — Design Plan

> **Scope marker.** This is design work on the `feat/personaplex-mvp` branch of the
> `shuawest/vllm-omni` fork. It is **not** intended for submission to
> `vllm-project/vllm-omni`. It tracks community conventions only so the code stays
> easy to rebase onto upstream.

## Goal

Add turn-based speech-to-speech support for **NVIDIA PersonaPlex-7B-v1** to
vLLM-Omni, running disconnected on a Jetson Orin Nano 8 GB, built and validated
first on a DGX Spark (GB10, aarch64) for architecture parity.

PersonaPlex is built on the [Kyutai Moshi](https://github.com/kyutai-labs/moshi)
architecture. The long-term promise of the model is **full-duplex** conversation
(concurrent listen / speak with barge-in). This plan targets the MVP — turn-based
speech-in / speech-out — that the community has asked for in
[vllm-project/vllm-omni#1335](https://github.com/vllm-project/vllm-omni/issues/1335).
Full-duplex behavior is explicitly out of scope for Phase 1 and is tracked in
`phase2-fullduplex.md`.

## Document index

| File                                 | Purpose                                                                          |
| ------------------------------------ | -------------------------------------------------------------------------------- |
| [`00-context.md`](00-context.md)     | Why this work exists, target hardware, constraints, non-goals.                   |
| [`01-architecture.md`](01-architecture.md) | Moshi / PersonaPlex architecture deep-dive; Mimi codec, Helium, depth decoder. |
| [`02-vllm-omni-mapping.md`](02-vllm-omni-mapping.md) | Map Moshi components onto vLLM-Omni's stage / AR-module abstractions.    |
| [`03-stage-design.md`](03-stage-design.md) | Stage layout, YAML stage config, stage input processors, sampling params.   |
| [`04-model-module-layout.md`](04-model-module-layout.md) | File-by-file layout under `vllm_omni/model_executor/models/personaplex/`. |
| [`05-weights-and-config.md`](05-weights-and-config.md) | HF checkpoint layout, `WeightsMapper`, trust_remote_code considerations.  |
| [`06-inputs-outputs.md`](06-inputs-outputs.md) | Prompt / audio input pipeline, output audio reconstruction, API shape.      |
| [`07-quantization-orin.md`](07-quantization-orin.md) | Memory budget on Orin Nano 8 GB, INT4/INT8/W8A8 options, fallback plan. |
| [`08-build-and-test-plan.md`](08-build-and-test-plan.md) | Build on DGX Spark, e2e tests, then cross-build / deploy to Orin Nano.   |
| [`09-risks-and-open-questions.md`](09-risks-and-open-questions.md) | Known risks, required decisions, upstream-dependent items.          |
| [`10-phase2-fullduplex.md`](10-phase2-fullduplex.md) | Rough design for eventual full-duplex support — out of scope for MVP.    |
| [`11-work-breakdown.md`](11-work-breakdown.md) | Ordered task list mapping to commits / PRs on the fork.                     |
| [`12-dgxe-findings.md`](12-dgxe-findings.md)   | **Reality check after dgxe inspection.** Errata for docs 01/02/04/05/06 — read this before writing code. |

## TL;DR

> **Correction — read [`12-dgxe-findings.md`](12-dgxe-findings.md) alongside this TL;DR.**
> After actually inspecting `nvidia/personaplex-7b-v1` on `dgxe` we learned:
> - PersonaPlex is **not** loadable via HF `transformers.MoshiForConditionalGeneration`
>   (its `config.json` is only `{"model_type": "personaplex", "version": "7b-v1"}`
>   and its safetensor keys are Kyutai-native).
> - `dep_q = 16` — it is a dual-stream model (8 Moshi audio codebooks + 8 user
>   audio codebooks), not single-stream like stock Kyutai Moshi.
> - Implementation strategy shifts from "use HF Moshi classes" to "vendor
>   NVIDIA's `moshi_personaplex` sources under `models/personaplex/_moshi/`".
> - The 2-stage pipeline (Unified → Mimi) is unchanged.

1. Mirror the Qwen3-Omni three-stage layout because Moshi's decomposition cleanly
   matches it:
   - **Stage 0 — Helium / main decoder** (AR, text + audio embedding → text logits
     and `temporal_context` hidden state). Maps to HF `MoshiForCausalLM`.
   - **Stage 1 — Depth decoder** (AR over codebooks, not time; consumes
     `temporal_context` and produces RVQ codec codes for a frame). Maps to HF
     `MoshiDepthDecoder`.
   - **Stage 2 — Mimi decoder** (non-AR "generation" stage; RVQ codes → 24 kHz
     waveform). Maps to HF `MimiModel.decode`.
2. Use HuggingFace Transformers' native `MoshiForConditionalGeneration` /
   `MimiModel` classes as the in-tree backing implementation (no `trust_remote_code`
   detour, no vendored Kyutai code). PersonaPlex ships as a Moshi-architecture
   checkpoint, so we load it via `model_type == "moshi"`.
3. MVP loop is turn-based: user audio → Mimi encode → Helium prefill → sample N
   frames (Helium + depth-decoder per frame) → Mimi decode → WAV out. The user
   audio codebooks for the "listen" stream are fed as zero-padded silence during
   Moshi generation, matching the HF inference recipe.
4. Target build host: **DGX Spark (dgxe, GB10, aarch64, CUDA 12.0)**. Target
   deployment: **Jetson Orin Nano 8 GB (Ampere, aarch64)**. Both ARM64, which keeps
   Python wheels and most C++/CUDA extensions portable.
5. Tight memory on Orin requires W4 or W8 weight quantization. The plan calls for
   validating bf16 on DGX Spark first, then narrowing to a working int8/int4 path
   on Orin in a follow-up phase.

## Non-goals for this phase

- Full-duplex / overlap / barge-in. The HF `MoshiForConditionalGeneration` path
  already assumes the user stream is silence during generation, so Phase 1 inherits
  that limitation. Phase 2 is sketched in [`10-phase2-fullduplex.md`](10-phase2-fullduplex.md).
- Streaming WebSocket API. Phase 1 is offline batch + a minimal CLI example.
- NPU/ROCm ports. CUDA only for now.
- Submitting to upstream `vllm-project/vllm-omni`. This stays on the fork.
