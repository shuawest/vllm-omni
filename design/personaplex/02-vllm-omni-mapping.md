# 02 — Mapping Moshi onto vLLM-Omni

> **⚠ Corrections (2026-04) — see [`12-dgxe-findings.md`](12-dgxe-findings.md).**
> The two-stage shape (Unified → Mimi) and the Option A / Option B decision
> below are still correct. What changed after `dgxe` inspection:
>
> - The unified stage wraps **vendored NVIDIA `LMModel`**, not HF
>   `MoshiForConditionalGeneration`. See doc 12 §"Implementation strategy".
> - The inner depth-decoder loop runs for **16 codebook steps per frame**,
>   not 8 — the per-frame compute budget doubles vs. doc 06's estimate.
> - Cross-stage payload `moshi_audio_codes` is the **first 8 rows** (indices
>   `[0..7]`) of the unified stage's `[16, T]` audio buffer; the user-audio
>   rows `[8..15]` are written but discarded in turn-based mode.
>
> Rest of this doc kept as original intent.

This document is the central design decision for the MVP. It answers:

> *How do Moshi's three components fit into vLLM-Omni's stage / AR-module
> abstractions without bending the framework into a new shape?*

## Recap: vLLM-Omni's primitives

From `docs/contributing/model/adding_omni_model.md` and `docs/design/module/ar_module.md`:

- A model is a **multi-stage pipeline**, described in YAML under
  `vllm_omni/model_executor/stage_configs/`.
- Each stage runs its own `AsyncOmniEngine` with its own `worker_type`:
  - `worker_type: ar` → `GPUARModelRunner`, paged-KV, standard vLLM sampling.
  - `worker_type: generation` → `GPUGenerationModelRunner`, single-shot forward
    with no KV-cache and no sampling. Used for Mimi-style codec decoders.
- Inter-stage data flow goes through **stage input processors** declared in
  `vllm_omni/model_executor/stage_input_processors/`, wired via
  `custom_process_input_func` in the YAML.
- The model class itself lives under
  `vllm_omni/model_executor/models/<model>/` and is registered in
  `vllm_omni/model_executor/models/registry.py`.
- Intermediate hidden states cross stage boundaries via the `multimodal_outputs`
  dict on `OmniOutput` and land in `pooler_output` on the model-runner output.

This is exactly how Qwen3-Omni, MiMo-Audio, Qwen3-TTS, and Fish Speech S2 Pro all
work.

## Proposed stage layout

Three stages, matching Qwen3-Omni's Thinker → Talker → Code2Wav shape:

```
┌────────────────────────────────────┐
│ Stage 0: PersonaPlexHelium          │
│   worker_type: ar                   │
│   - Input: text tokens + (optional) │
│     pre-encoded user audio codes    │
│   - Forward: main decoder (Helium)  │
│   - Output: next text token +       │
│     temporal_context hidden state   │
│   - Runs for N frames (one step     │
│     per generated frame)            │
└────────────────────────────────────┘
             │
             │ stage_input_processor: helium2depth
             │ (carries temporal_context + text token)
             ▼
┌────────────────────────────────────┐
│ Stage 1: PersonaPlexDepthDecoder    │
│   worker_type: ar                   │
│   - Input: temporal_context, text   │
│     token, previous frames' audio   │
│     codes                           │
│   - Forward: depth decoder (8-step  │
│     AR loop over codebook dim)      │
│   - Output: 8 codec tokens for this │
│     frame                           │
└────────────────────────────────────┘
             │
             │ stage_input_processor: depth2mimi
             │ (stacks frames, reshapes to [n_q, T])
             ▼
┌────────────────────────────────────┐
│ Stage 2: PersonaPlexMimiDecoder     │
│   worker_type: generation           │
│   - Input: codec tokens [n_q, T]    │
│   - Forward: MimiModel.decode       │
│   - Output: 24 kHz waveform         │
└────────────────────────────────────┘
```

## Design decision: **in-step coupling vs. per-step coupling between Helium and depth decoder**

This is the one non-obvious decision. In a Moshi step you need text token ↔
audio codes in lock-step: Helium samples a text token, the depth decoder then
samples 8 audio tokens conditioned on that text token **and** the temporal
context, and those 8 audio tokens (or at least the first one) feed back into
Helium's embedding for the *next* step.

Two ways to implement that in vLLM-Omni:

### Option A — Collapse into one stage (`PersonaPlexUnified`, single AR worker)

Put Helium *and* the depth decoder in the same stage. The depth decoder runs as
an inner loop inside the model's `forward()`, exactly the way Kyutai's PyTorch
implementation works. Stage 0 produces flat codec tokens plus text tokens per
step; stage 1 (Mimi) decodes.

- **Pros**
  - Feedback path stays on-device; no cross-process serialization on every frame.
  - Matches the MiMo-Audio single-AR + code2wav shape, which vLLM-Omni already
    supports well.
  - Lower latency — each step is one `execute_model` call instead of two.
  - Much simpler stage config (2 stages instead of 3).
  - Doesn't fight vLLM's KV-cache (only the main decoder has a long-context KV
    cache; the depth decoder has zero persistent state between frames).
- **Cons**
  - The depth-decoder loop is hand-rolled inside `forward()` instead of using
    `GPUARModelRunner` machinery.
  - We lose the ability to quantize the depth decoder with a different quant
    config than the main decoder via stage YAML — we'd have to do it at class
    init instead.

### Option B — Two separate AR stages (Helium, DepthDecoder)

Run the depth decoder as its own stage with its own AR worker. Each frame would
bounce between stages 0 and 1.

- **Pros**
  - More "vLLM-Omni native"; symmetric with Qwen3-Omni's thinker/talker split.
  - Natural place to slot in Phase 2 streaming / per-stage device placement.
- **Cons**
  - Per-frame (12.5 Hz → every 80 ms) stage transitions and serializations are
    exactly what vLLM-Omni's stage infrastructure is *not* optimized for; stage
    hand-offs assume request-level granularity or chunked transfers.
  - The depth decoder's outer context is 1 frame wide (it re-initializes every
    step), so there is no benefit from letting `GPUARModelRunner` manage a
    per-request KV cache across frames.
  - Feeding Helium's next step with the audio token just sampled by the depth
    decoder introduces a tight cyclic dependency that vLLM-Omni's DAG-shaped
    pipeline does not model natively.

### Decision: **Option A for MVP.**

Reasoning: the depth decoder is a short, state-less inner loop. Making it a
vLLM-Omni AR stage would be fighting the framework and paying cross-process
serialization on every 80 ms tick. Collapsing into one stage is how MiMo-Audio's
`MiMoAudioLLM` handles its own intra-step loop today (see
`vllm_omni/model_executor/models/mimo_audio/mimo_audio_llm.py`), and that model
also works at per-frame granularity.

The resulting two-stage pipeline becomes:

```
Stage 0: PersonaPlexUnified   (worker_type: ar)
         — Helium + depth decoder, tight inner loop
         — emits (text_token, [8 codec tokens]) per step
         — per-frame codec codes accumulate in multimodal_output
Stage 1: PersonaPlexMimiDecoder (worker_type: generation)
         — Mimi.decode on the accumulated codec codes
         — emits 24 kHz WAV
```

This is structurally equivalent to Qwen3-TTS's `talker → code2wav` layout (see
`vllm_omni/model_executor/stage_configs/qwen3_tts.yaml`), which is why the
community reviewers pointed at Qwen3-TTS PRs as the reference path for issue
#1335.

## Where the hidden-state handoff lives

In Option A, the *only* cross-stage payload is the accumulated codec code
tensor. This is nearly identical to Qwen3-Omni's `talker → code2wav` transition
in `stage_input_processors/qwen3_omni.py:talker2code2wav`:

```python
codec_codes = (
    output.multimodal_output["code_predictor_codes"]
    .to(torch.long)
    .transpose(0, 1)
    .cpu()
    .reshape(-1)
    .tolist()
)
```

We'll do the same thing with a key named `"moshi_audio_codes"` that stores the
`[n_q, T]` tensor. `stage_input_processors/personaplex.py:unified2mimi` flattens
it to the 1D `prompt_token_ids` the Mimi generation worker consumes.

## Summary of stages, runners, and workers

| Stage | Model class                             | worker_type | scheduler                                                | engine_output_type |
| ----- | --------------------------------------- | ----------- | -------------------------------------------------------- | ------------------ |
| 0     | `PersonaPlexUnifiedForConditionalGeneration` | `ar`   | `vllm_omni.core.sched.omni_ar_scheduler.OmniARScheduler` | `latent`           |
| 1     | `PersonaPlexMimiDecoder`                | `generation`| `vllm_omni.core.sched.omni_generation_scheduler.OmniGenerationScheduler` | `audio` |

Stage 0 `final_output: false` (or set `final_output_type: text` if we also
want to expose the inner-monologue text transcript — likely useful for debugging).
Stage 1 `final_output: true, final_output_type: audio`.
