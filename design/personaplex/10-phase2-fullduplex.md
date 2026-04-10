# 10 — Phase 2: full-duplex (out of scope for MVP)

This document is a sketch only. It exists so that:

1. The MVP doesn't accidentally make full-duplex impossible.
2. There's a known landing place for design notes when the time comes.

## What "full-duplex" actually means here

In the Moshi architecture full-duplex means:

- The user audio stream is **continuously fed to Helium**, frame by frame, even
  while Moshi is generating its own audio output.
- Moshi's text and audio outputs are sampled in real time, so the model can
  respond to (or be interrupted by) what the user is saying *in the same pass*.
- The decoder loop runs at a fixed 12.5 Hz wall-clock cadence, not as fast as
  the GPU can manage. Because the model conditions on real-time user input, it
  can't run ahead.

PersonaPlex's headline numbers from FullDuplexBench:

- Smooth turn-taking latency: 170 ms (user stops → Moshi starts).
- User interruption latency: 240 ms (user starts → Moshi stops).

The MVP doesn't try to hit these. The MVP is "user records a complete utterance,
Moshi responds, repeat" — closer to a streaming TTS than a duplex conversation.

## What the MVP must NOT do that would block Phase 2

These are forward-compatibility constraints on Phase 1 design choices:

1. **Don't hard-code the user audio codes as zeros inside `forward()`.** They
   must be a separate input embedding path that can be swapped for "live" user
   codes later. Phase 1 puts a `_user_audio_path()` method in the unified model
   even though it always feeds zeros, so Phase 2 can subclass / override it.
2. **Don't tie the unified stage's `max_tokens` to a hard wall-clock limit.**
   Phase 2 will need an external clock-driven loop; Phase 1 should still use
   `max_tokens` but the loop has to be cancelable from the outside.
3. **Don't make the audio output buffer all-or-nothing.** Stage 1 (Mimi)
   already supports streaming via `async_chunk` (see Qwen3-TTS's
   `qwen3_tts_async_chunk.yaml`). Phase 1 generates the full turn before
   decoding, but the data structures should be the same shape Phase 2 needs
   (chunked codec frames with a `finished` flag), so Phase 2 only flips
   the `async_chunk` switch in the YAML.

## High-level Phase 2 architecture

Three new things relative to Phase 1:

### 1. A real-time orchestrator

Sits outside vLLM-Omni and:

- Accepts a continuous audio input stream (24 kHz).
- Encodes user audio with `MimiModel.encode` in 80 ms windows.
- Pushes user codes into a thread-safe queue keyed by request id.
- Pulls Moshi audio codes off the per-request output stream and decodes them
  through Mimi in the same 80 ms windows.
- Handles cancellation (interrupts) by sending an explicit "cancel" signal to
  the unified stage between frames.

This is similar in spirit to vllm-omni's existing `AsyncOmniEngine` but
operates at a finer granularity. Likely lives under
`vllm_omni/entrypoints/duplex/personaplex_duplex.py`.

### 2. Per-frame user audio injection

Phase 1's `forward()` looks at `runtime_additional_information["user_audio_codes_cpu"]`
once during prefill. Phase 2 needs the runner to:

- Append a new user audio frame to the input embedding **on every decode
  step**, not just prefill.
- Receive that frame from the orchestrator queue described above, with a
  bounded wait so the GPU doesn't stall if user audio is briefly missing.

This is a vllm-omni framework extension. The simplest hook is to use
`runtime_additional_information` on every step (which `OmniGPUModelRunner`
already supports) but pump it from a separate thread.

### 3. Streaming Mimi decode with sliding window

The Mimi decoder is a conv stack with receptive field > 80 ms, so a naïve
"decode this one frame" produces clicks at chunk boundaries. Qwen3-TTS's
`code2wav` stage already solves this with `codec_chunk_frames` and
`codec_left_context_frames` knobs (see
`vllm_omni/model_executor/stage_input_processors/qwen3_omni.py:talker2code2wav_async_chunk`).
We will copy that exact pattern.

## What this gives us

Phase 2, when implemented, gives the disconnected robot:

- The 240 ms interruption latency that motivated picking PersonaPlex in the
  first place.
- A WebSocket / WebRTC-style streaming API on top of the existing vLLM-Omni
  OpenAI server.

## Pre-conditions for starting Phase 2

1. Phase 1 is shipped, runs end-to-end on Orin Nano with int4 quantization,
   and the audio quality is acceptable.
2. We have a verified frames-per-second number on Orin for the unified stage.
   If int4 PersonaPlex on Orin can't sustain 12.5 fps for the decode loop,
   Phase 2 is *physically* impossible on that hardware regardless of what
   software we write, and we'd need to revisit the hardware choice.
