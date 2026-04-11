# 06 — Inputs, outputs, and the unified-stage forward pass

> **⚠ Corrections (2026-04) — see [`12-dgxe-findings.md`](12-dgxe-findings.md).**
> Read alongside doc 12. Main deltas in this doc:
>
> - `dep_q = 16`, so the inner depth-decoder loop below runs **16 times per
>   frame**, not 8. The compute-budget table at the bottom assumes 8 and is
>   optimistic by ~2×.
> - `_run_depth_decoder` targets NVIDIA's `LMModel.forward_depformer(cb_index,
>   sequence, transformer_out)`, **not** HF's `MoshiDepthDecoder`. The
>   pseudocode below is approximately right in spirit but the method names
>   are wrong — see doc 12 §"NVIDIA's LMModel forward pass".
> - `_embed_frames` sums the **text embedding + 16 per-codebook audio
>   embeddings** (8 Moshi rows + 8 user rows). In turn-based mode the user
>   rows are zeros. The `audio_embed` ModuleList has length 16, not 8.
> - `_frames_buffer` shape is `[16, T]` on the unified stage's side.
>   `multimodal_outputs["moshi_audio_codes"]` exposes only the Moshi half
>   (rows `[0..7]`) to the Mimi stage.
>
> Rest of this doc kept as original intent.

This doc traces a full request through the MVP pipeline, focusing on the tricky
bit: the unified stage's `forward()` method.

## Client API shape (Phase 1)

```python
from vllm_omni.entrypoints.omni import Omni

omni = Omni(
    model="nvidia/personaplex-7b-v1",
    stage_config="personaplex.yaml",
    # Optional voice + role prompts
)

result = omni.generate({
    "prompt": "You are a helpful, friendly robot companion.",
    "multi_modal_data": {"audio": user_audio_waveform_24k},
    "additional_information": {
        "voice_prompt": voice_prompt_codes,  # loaded from NATF2.pt
    },
}, sampling_params_list=[text_sampling_params, mimi_sampling_params])
```

`result.multimodal_output["audio"]` is a 1-D `float32` tensor at 24 kHz. The
example script writes it out as WAV.

## Input preprocessing (before stage 0)

Implemented in a thin input processor helper (no new `InputProcessor` class
needed — PersonaPlex piggybacks on the stage-0 upstream input processor and we
only extend it via `additional_information`).

1. **Text persona prompt** → tokenize with the Moshi SentencePiece tokenizer.
   This becomes the initial `prompt_token_ids` for Helium. Moshi treats the
   text stream as "inner monologue", so a short persona + system prompt goes
   in as the opening text tokens.
2. **User audio waveform** → `MimiModel.encode(user_audio_24k)` on the CPU (or
   on the stage-0 GPU during first prefill). Produces
   `user_audio_codes: [n_q, T_user]`. We only keep the first `dep_q` rows
   (Moshi's main decoder only uses the `dep_q` codebooks that the depth decoder
   also models).
3. **Voice prompt** (optional) → already pre-encoded; loaded from `.pt`.
4. We zero-pad the text stream to the same length `T_user` (matching Moshi's
   synchronization convention — one text position per audio frame). If the
   persona is longer than `T_user`, we extend `T_user` accordingly and zero-pad
   the audio stream on the left.

All of this is packed into `OmniTokensPrompt`:

```python
OmniTokensPrompt(
    prompt_token_ids=helium_prefill_text_tokens,    # len == T_prefill
    additional_information={
        "user_audio_codes_cpu": user_audio_codes,    # [dep_q, T_prefill], long
        "voice_prompt_codes_cpu": voice_prompt,      # optional
    },
    multi_modal_data=None,
)
```

vLLM-Omni's `OmniGPUModelRunner` already knows how to serialize
`additional_information` through the scheduler and hand it to `forward()` via
`runtime_additional_information`.

## Unified-stage `forward()`: prefill step

```python
def forward(self, input_ids, positions, inputs_embeds=None, **kwargs):
    runtime = kwargs.get("runtime_additional_information") or {}
    is_prefill = ... # standard vLLM check; len(prompt) > 1 effectively

    if is_prefill:
        user_codes = runtime["user_audio_codes_cpu"].to(input_ids.device)  # [dep_q, T]
        voice_codes = runtime.get("voice_prompt_codes_cpu")
        if voice_codes is not None:
            voice_codes = voice_codes.to(input_ids.device)
            user_codes = torch.cat([voice_codes, user_codes], dim=1)
            # Extend text stream with pad tokens for the prepended voice frames.
            pad_id = self.main_decoder.config.pad_token_id
            pad_prefix = torch.full(
                (voice_codes.shape[1],), pad_id,
                dtype=input_ids.dtype, device=input_ids.device,
            )
            input_ids = torch.cat([pad_prefix, input_ids], dim=0)
            positions = torch.arange(
                input_ids.shape[0], device=input_ids.device, dtype=positions.dtype,
            )

        # Build the combined embedding: text + audio_embed(audio_codes).
        inputs_embeds = self._embed_frames(input_ids, user_codes)
```

`_embed_frames` sums the text embedding with the per-codebook audio embeddings,
mirroring `MoshiDecoder.forward`:

```python
def _embed_frames(self, text_tokens, audio_codes):
    # text_tokens: [T], audio_codes: [dep_q, T]
    embeds = self.main_decoder.model.embed_tokens(text_tokens)  # [T, d]
    for i in range(self.dep_q):
        embeds = embeds + self.audio_embed[i](audio_codes[i])
    # The "user" side is zeros in Phase 1 — do not add user_audio_embed.
    return embeds
```

Then the standard vLLM forward through Helium's paged-KV transformer:

```python
    hidden_states = self.main_decoder.model(
        input_ids=None,           # using inputs_embeds
        positions=positions,
        inputs_embeds=inputs_embeds,
    )
    logits = self.main_decoder.compute_logits(hidden_states, sampling_metadata=None)
```

Hidden states here are the `temporal_context` — we capture the last position's
hidden state for use by the depth decoder below.

## Unified-stage `forward()`: decode step (the audio inner loop)

The outer vLLM-Omni loop samples one text token per step. Inside `forward()`,
for each *new* frame we also run the depth decoder to get 8 audio codebook IDs.

```python
    # Run depth decoder for the latest frame only.
    latest_ctx = hidden_states[-1:, :]                  # [1, d]
    latest_text_token = input_ids[-1:]                   # [1]
    audio_codes_frame = self._run_depth_decoder(
        latest_ctx, latest_text_token,
    )                                                     # [dep_q, 1] long

    # Stash the codes. vLLM-Omni will carry multimodal_outputs across steps.
    accumulated = getattr(self, "_frames_buffer", None)
    if accumulated is None or is_prefill:
        accumulated = []
    accumulated.append(audio_codes_frame)
    self._frames_buffer = accumulated

    return OmniOutput(
        text_hidden_states=hidden_states,
        multimodal_outputs={
            # Stage 1 reads this at the end of the request.
            "moshi_audio_codes": torch.cat(accumulated, dim=1),
        },
    )
```

### `_run_depth_decoder`

Short inner loop, plain PyTorch, no vLLM KV cache:

```python
def _run_depth_decoder(self, temporal_ctx, text_token):
    # temporal_ctx: [1, d_main], text_token: [1]
    h = self.depth_decoder.project_input(temporal_ctx)  # [1, d_depth]
    generated = []
    current = self.depth_decoder.embed_text_token(text_token)  # codebook-0 input
    for i in range(self.dep_q):
        logits_i = self.depth_decoder.step(h, current, layer_idx=i)  # per-codebook head
        code_i = torch.multinomial(
            torch.softmax(logits_i / self.audio_temperature, dim=-1),
            num_samples=1,
        ).squeeze(-1)                                    # [1]
        generated.append(code_i)
        current = self.depth_decoder.embed_audio_codebook(code_i, i)
    return torch.stack(generated, dim=0).unsqueeze(-1)  # [dep_q, 1]
```

The exact method names in `MoshiDepthDecoder` will be checked against the
transformers source. The shape and flow above match the reference Kyutai
implementation; the names on HF's class may differ slightly.

### Feedback path into the next step

After a step, the next Helium step needs the just-sampled text token *and* the
just-sampled audio codes on its input embedding. vLLM's outer loop handles
text-token feedback automatically (it appends `sampled_text_token` to
`input_ids` before calling `forward()` again). We need to add the audio-code
feedback ourselves.

The cleanest way: override `get_input_embeddings` on the unified model and
consult `self._frames_buffer[-1]` when building the single-token decode-step
embedding. This mirrors how MiMo-Audio handles span-code interleaving in
`mimo_audio_llm.py`. Pseudocode for the decode-step embedding path:

```python
def get_input_embeddings(self, input_ids):
    # Called by vLLM on each decode step with a single new token.
    base = self.main_decoder.model.embed_tokens(input_ids)  # [1, d]
    last_codes = self._frames_buffer[-1] if self._frames_buffer else None
    if last_codes is not None:
        for i in range(self.dep_q):
            base = base + self.audio_embed[i](last_codes[i, 0:1])
    return base
```

This is the single most fragile piece of the design and it's worth a
stand-alone unit test on a toy Moshi config before trying to run the real
7B — documented in `08-build-and-test-plan.md`.

## Mimi decoder stage (stage 1) flow

Trivial compared to stage 0:

1. Read flat codec tokens from `input_ids`.
2. Reshape to `[1, dep_q, num_frames]`.
3. Call `self.mimi.decode(codes).audio_values`.
4. Return audio waveform under `multimodal_outputs["audio"]`.
5. `MultimodalOutputProcessor` routes `final_output_type: audio` to the client.

## End-to-end timing (informational, to verify on dgxe)

| Step                                      | Expected time, bf16, dgxe | Notes                           |
| ----------------------------------------- | ------------------------- | ------------------------------- |
| Mimi encode 5 s of user audio             | < 50 ms                   | runs on CPU is fine             |
| Helium prefill (T ≈ 70 frames)            | < 300 ms                  | one big paged-attn call         |
| Per-frame decode (Helium + depth + embed) | 20–40 ms                  | 25 frames/s target for "1x RT"  |
| Mimi decode 5 s of audio                  | < 50 ms                   | single conv forward             |

This is the metric table we actually fill in during `08-build-and-test-plan.md`
phase 3.
