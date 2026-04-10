# 03 — Stage design and YAML layout

## Stage config file

Path: `vllm_omni/model_executor/stage_configs/personaplex.yaml`

```yaml
# Stage config for running PersonaPlex (Moshi architecture) with a 2-stage layout.
# Stage 0: Unified Helium main decoder + depth decoder (tight inner loop)
# Stage 1: Mimi neural codec decoder (codec codes -> 24 kHz waveform)
#
# This config has only been validated on a DGX Spark (GB10) with bf16 so far.
# Running on Jetson Orin Nano 8 GB requires tier-2 or tier-3 quantization
# (see design/personaplex/07-quantization-orin.md).

async_chunk: false

stage_args:
  - stage_id: 0
    stage_type: llm
    is_comprehension: true
    runtime:
      devices: "0"
    engine_args:
      model_stage: unified
      max_num_seqs: 4
      model_arch: PersonaPlexUnifiedForConditionalGeneration
      worker_type: ar
      scheduler_cls: vllm_omni.core.sched.omni_ar_scheduler.OmniARScheduler
      gpu_memory_utilization: 0.7
      enforce_eager: false
      trust_remote_code: false  # Moshi is native in transformers; no remote code.
      engine_output_type: latent  # Emits audio codes via multimodal_output.
      distributed_executor_backend: "mp"
      enable_prefix_caching: false
      max_num_batched_tokens: 4096
      max_model_len: 8192
      tensor_parallel_size: 1
    final_output: false
    default_sampling_params:
      temperature: 0.8
      top_p: 0.95
      top_k: 250
      max_tokens: 500          # 500 Moshi frames ≈ 40 s of audio at 12.5 Hz.
      seed: 42
      detokenize: false
      repetition_penalty: 1.0
      # Moshi's text stream has an EPAD / silence token; we let the audio
      # generation decide when to stop via max_tokens for Phase 1.

  - stage_id: 1
    stage_type: llm
    runtime:
      devices: "0"
    engine_args:
      model_stage: mimi_decoder
      max_num_seqs: 1
      model_arch: PersonaPlexMimiDecoder
      worker_type: generation
      scheduler_cls: vllm_omni.core.sched.omni_generation_scheduler.OmniGenerationScheduler
      enforce_eager: true
      trust_remote_code: false
      async_scheduling: false
      enable_prefix_caching: false
      engine_output_type: audio
      gpu_memory_utilization: 0.2
      distributed_executor_backend: "mp"
      # dep_q=8 codebooks, up to ~500 frames -> 4000 discrete codes.
      # Leave headroom for long generations.
      max_num_batched_tokens: 16384
      max_model_len: 16384
    engine_input_source: [0]
    custom_process_input_func: vllm_omni.model_executor.stage_input_processors.personaplex.unified2mimi
    final_output: true
    final_output_type: audio
    default_sampling_params:
      temperature: 0.0
      top_p: 1.0
      top_k: -1
      max_tokens: 1
      seed: 42
      detokenize: false
      repetition_penalty: 1.0
```

### Design notes on each field

- **`max_num_seqs: 4`** — Moshi is big and Orin is small. On DGX Spark we can go
  higher; the example config starts conservative.
- **`max_tokens: 500`** — 500 main-decoder steps, each emitting one audio frame.
  At 12.5 Hz frame rate that's ~40 s of speech, which matches PersonaPlex's
  target turn length.
- **`engine_output_type: latent`** for stage 0 — tells `MultimodalOutputProcessor`
  to route the output into `multimodal_output`, where `stage_input_processors`
  can pick it up.
- **`enforce_eager: true`** on stage 1 — the Mimi decoder is a conv stack; vLLM's
  CUDA graph capture does not help it and has historically broken on small
  batch-1 generation models. Matches how Qwen3-TTS's code2wav stage is set up.
- **`tensor_parallel_size: 1`** — Orin has a single GPU. DGX Spark has one GB10
  chip. Keep TP=1 for the MVP; revisit if we later add `dgxe`-only throughput
  runs.
- **`async_chunk: false`** — Async chunk streaming is a Phase 2 concern (for
  streaming WAV output). For MVP we generate the full turn then decode.
- No `input_connectors`/`output_connectors` block — we rely on the default stage
  client transport (shared memory within a single host). Qwen3-TTS uses a named
  `SharedMemoryConnector` because it wants frame-aligned streaming; we don't, so
  the simpler default is fine.

## Sampling parameter strategy

Moshi's inner-monologue text head has a fairly specific sweet spot (Kyutai's
reference code uses temperature ~0.8 for text and lower for audio). For MVP we
expose the same defaults via `default_sampling_params`. In the unified model we
override the audio-side sampler internally — the depth decoder runs with
`temperature ≈ 0.6` per Kyutai's defaults regardless of what the outer sampler
says. That override is documented on the model class, not the YAML, because the
depth decoder is an internal loop.

## Stage input processors

### `helium2depth` — NOT IMPLEMENTED

Per the Option A decision in `02-vllm-omni-mapping.md`, this transition does not
exist as a standalone processor; it is handled inside the unified model's
`forward()`. Kept here only as a note so future readers looking for a "missing"
processor understand why.

### `unified2mimi`

Path: `vllm_omni/model_executor/stage_input_processors/personaplex.py`

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage input processor for PersonaPlex: unified AR -> Mimi decoder transition."""

from typing import Any

import torch
from vllm.inputs import TextPrompt

from vllm_omni.inputs.data import OmniTokensPrompt


def unified2mimi(
    stage_list: list[Any],
    engine_input_source: list[int],
    prompt: OmniTokensPrompt | TextPrompt | None = None,
    requires_multimodal_data: bool = False,
) -> list[OmniTokensPrompt]:
    """Convert unified-stage codec outputs to Mimi decoder inputs.

    The unified stage accumulates Moshi audio codebook codes under
    ``multimodal_output["moshi_audio_codes"]`` as a ``[dep_q, T]`` tensor.
    Mimi's decoder takes flat codec tokens ``[dep_q * T]``, so we transpose
    and reshape here.

    This mirrors ``talker2code2wav`` in ``stage_input_processors/qwen3_omni.py``.
    """
    source_stage_id = engine_input_source[0]
    unified_outputs = stage_list[source_stage_id].engine_outputs
    mimi_inputs: list[OmniTokensPrompt] = []

    for unified_output in unified_outputs:
        output = unified_output.outputs[0]
        # Shape: [dep_q, num_frames], dtype=long.
        audio_codes = output.multimodal_output["moshi_audio_codes"]
        flat_codes = (
            audio_codes.to(torch.long)
            .transpose(0, 1)  # [T, dep_q]
            .cpu()
            .reshape(-1)      # [T * dep_q], row-major by frame
            .tolist()
        )

        mimi_inputs.append(
            OmniTokensPrompt(
                prompt_token_ids=flat_codes,
                additional_information={
                    "dep_q": int(audio_codes.shape[0]),
                    "num_frames": int(audio_codes.shape[1]),
                },
                multi_modal_data=None,
                mm_processor_kwargs=None,
            )
        )

    return mimi_inputs
```

The Mimi-decoder stage reads `dep_q` and `num_frames` from
`additional_information` to reshape back into `[n_q, T]` before calling
`MimiModel.decode`.

## Opening up the text transcript (optional, Phase 1 stretch)

If we want users to see Moshi's inner-monologue transcript alongside the audio:

1. Flip stage 0 to `final_output: true, final_output_type: text` in addition to
   the current audio flow (the framework supports multiple `final_output`s).
2. Have `PersonaPlexUnifiedForConditionalGeneration.forward()` detokenize the
   sampled text stream with the HF tokenizer before emitting.

This is nice-to-have for debugging and worth ~20 lines of code. Including it in
the MVP is tentative; the checklist in `11-work-breakdown.md` marks it `stretch`.
