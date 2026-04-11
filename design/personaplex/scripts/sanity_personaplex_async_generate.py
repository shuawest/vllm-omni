"""PersonaPlex end-to-end ``omni.generate()`` sanity.

Follows ``sanity_personaplex_async_engine.py`` (which proved the boot
path alone) by actually driving one request through the booted
``AsyncOmniEngine`` — Stage 0 (``PersonaPlexUnifiedForConditionalGeneration``
via ``OmniARScheduler``) → Stage 1 (``PersonaPlexMimiDecoder`` via
``OmniGenerationScheduler``). Success means the orchestrator
emits a ``multimodal_output["audio"]`` (or equivalent) for the final
stage and exits cleanly.

**What we pass in.** PersonaPlex is a codec-driven model: the real
per-frame audio flows through ``runtime_additional_information``,
not ``prompt_token_ids``. But vllm-omni's Stage 0 scheduler still
requires at least one prompt token for bookkeeping (num_prompt_tokens,
KV slot allocation etc.). So we hand it a dummy 1-token prompt and
let the forward() loop generate N frames' worth of Moshi codes using
the SILENCE_TOKENS fallback inside ``_step_frame``. That's TTS-only
mode — no microphone input — which is exactly what
``sanity_personaplex_live_forward.py`` already validated in isolation.

**How we bound the run.** Default ``personaplex.yaml`` sets
``max_tokens=750`` on stage 0 (60 s of audio). For a boot-smoke test
we override this to a small number via ``SamplingParams`` so the
whole run completes in seconds rather than minutes.

**Expected failure modes.** This is the first cross-stage drive of
the real vllm-omni infrastructure against our model classes, so
things likely to surface:

1. Scheduler mis-match between PersonaPlex's "one token per step"
   contract and vLLM's expectation that token IDs from ``sample()``
   are real text tokens.
2. ``unified2mimi`` receiving stage-0 output in an unexpected
   shape (per-step [1, 8] vs accumulated [8, T]).
3. Stage 1's Mimi decoder choking on flat codes because its
   ``forward`` hasn't been implemented yet (skeleton-only in Phase 1).
4. Output marshalling — the orchestrator may not know how to turn
   a 24 kHz waveform tensor into a ``multimodal_output["audio"]``
   field because PersonaPlex is a non-standard modality in the
   registry.

Whatever fails first tells us the next piece to build or fix.

Usage on dgxe::

    source ~/vllm-omni-venv/bin/activate
    cd ~/dev/repos/vllm-omni
    python design/personaplex/scripts/sanity_personaplex_async_generate.py
"""

from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

# Set BEFORE importing vllm / vllm_omni so workers inherit the same
# multiproc method the fish_speech example uses.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


def _find_personaplex_snapshot() -> str:
    hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    root = hf_cache / "hub/models--nvidia--personaplex-7b-v1/snapshots"
    snapshots = sorted(root.iterdir())
    return str(snapshots[-1])


def _build_prompt(num_dummy_tokens: int = 1) -> dict:
    """Build a minimal PersonaPlex prompt for Stage 0.

    PersonaPlex ignores ``prompt_token_ids`` — its ``forward()`` never
    reads ``input_ids`` and drives LMGen from
    ``runtime_additional_information`` (or the SILENCE_TOKENS default).
    We still need SOMETHING in ``prompt_token_ids`` because the AR
    scheduler's bookkeeping uses ``num_prompt_tokens`` for slot
    allocation. One zero token is enough.
    """
    return {
        "prompt_token_ids": [0] * num_dummy_tokens,
        "additional_information": {
            # Sentinel the unified model's forward() picks up on its
            # first call; forces LMGen streaming state reset even if
            # positions[0] > 0 for any reason.
            "reset_stream": True,
        },
    }


def _summarize_output(ro) -> str:
    """Build a one-line summary of an ``OmniRequestOutput``."""
    if ro is None:
        return "<None>"
    parts = [f"request_id={getattr(ro, 'request_id', '?')}"]
    outs = getattr(ro, "outputs", None) or []
    parts.append(f"n_outputs={len(outs)}")
    if outs:
        o0 = outs[0]
        mm = getattr(o0, "multimodal_output", None)
        if isinstance(mm, dict):
            keys = sorted(mm.keys())
            parts.append(f"mm_keys={keys}")
            for k, v in mm.items():
                try:
                    import torch as _torch
                    if isinstance(v, _torch.Tensor):
                        parts.append(f"{k}.shape={tuple(v.shape)} dtype={v.dtype}")
                    elif isinstance(v, list):
                        parts.append(f"{k}.len={len(v)}")
                    else:
                        parts.append(f"{k}.type={type(v).__name__}")
                except Exception:
                    pass
        tok_ids = getattr(o0, "token_ids", None)
        if tok_ids is not None:
            parts.append(f"token_ids.len={len(tok_ids)}")
    parts.append(f"finished={getattr(ro, 'finished', '?')}")
    return " ".join(parts)


def main() -> int:
    print("=" * 70)
    print("PersonaPlex AsyncOmniEngine end-to-end generate() sanity")
    print("=" * 70)

    model_path = _find_personaplex_snapshot()
    stage_configs = "vllm_omni/model_executor/stage_configs/personaplex.yaml"
    print(f"model_path  : {model_path}")
    print(f"stage yaml  : {stage_configs}")

    # Import + boot
    t0 = time.time()
    try:
        import vllm_omni.model_executor.models.personaplex  # noqa: F401
        from vllm.sampling_params import SamplingParams

        from vllm_omni.entrypoints.omni import Omni
        print(f"[1] imports in {time.time() - t0:.2f}s")
    except Exception as e:
        print(f"[1] FAILED to import: {e!r}")
        traceback.print_exc()
        return 1

    t0 = time.time()
    try:
        omni = Omni(
            model=model_path,
            dtype="bfloat16",
            stage_configs_path=stage_configs,
            log_stats=False,
            stage_init_timeout=600,
            init_timeout=600,
        )
        print(f"[2] Omni booted in {time.time() - t0:.1f}s  "
              f"num_stages={omni.num_stages}")
    except Exception as e:
        print(f"\n[2] Omni boot FAILED after {time.time() - t0:.1f}s")
        print(f"    error: {type(e).__name__}: {e}")
        traceback.print_exc()
        return 2

    # Override max_tokens per-stage to keep the run short.
    #
    # ``omni.resolve_sampling_params_list(None)`` reuses
    # ``default_sampling_params`` from the yaml. We do that first, then
    # mutate the stage-0 budget down to 10 frames. Stage 1 keeps its
    # own default because we don't know the exact Mimi-side token
    # budget yet; the input processor builds the stage-1 prompt and
    # stage 1 stops on its own EOS or max_tokens, whichever comes first.
    N_FRAMES_SMOKE = 10
    try:
        sampling_params_list = list(omni.resolve_sampling_params_list(None))
        stage0_sp = sampling_params_list[0]
        if hasattr(stage0_sp, "max_tokens"):
            print(f"    stage-0 default max_tokens={stage0_sp.max_tokens}; "
                  f"overriding to {N_FRAMES_SMOKE}")
            stage0_sp.max_tokens = N_FRAMES_SMOKE
        # Keep stage-1 defaults.
        for i, sp in enumerate(sampling_params_list):
            print(f"    stage[{i}] sampling params: "
                  f"{type(sp).__name__}(max_tokens="
                  f"{getattr(sp, 'max_tokens', '?')})")
    except Exception as e:
        print(f"    [warn] could not pre-resolve sampling params: {e!r}")
        sampling_params_list = None

    prompt = _build_prompt(num_dummy_tokens=1)
    print(f"[3] prompt: {prompt}")

    print(f"\n[4] omni.generate() — {N_FRAMES_SMOKE} Moshi frames")
    t0 = time.time()
    try:
        outputs = omni.generate(
            [prompt],
            sampling_params_list=sampling_params_list,
            use_tqdm=False,
        )
        elapsed = time.time() - t0
        print(f"    generate() returned {len(outputs)} outputs "
              f"in {elapsed:.1f}s")
    except Exception as e:
        elapsed = time.time() - t0
        print(f"\n[4] generate() FAILED after {elapsed:.1f}s")
        print(f"    error: {type(e).__name__}: {e}")
        traceback.print_exc()
        try:
            omni.close()
        except Exception:
            pass
        return 3

    print()
    print("[5] output inspection")
    saved_wav_paths: list[str] = []
    for i, out in enumerate(outputs):
        print(f"    [{i}] type={type(out).__name__}")
        ro = getattr(out, "request_output", None) or out
        print(f"        {_summarize_output(ro)}")

        # Try to persist the decoded waveform so we can ``soxi`` / ``play``
        # it out-of-band from the dgxe shell. vllm-omni's output_processor
        # remaps stage-1 ``model_outputs`` → ``audio`` via
        # ``engine_output_type: audio``; ``sr`` rides along as a scalar.
        try:
            o0 = (ro.outputs or [None])[0]
            mm = getattr(o0, "multimodal_output", None) if o0 is not None else None
            if isinstance(mm, dict):
                import torch as _torch
                audio = mm.get("audio")
                sr = mm.get("sr")
                # ``audio`` may be a single tensor (single-shot stage 1),
                # a list of tensors (multi-step accumulation), or None.
                wav_tensor = None
                if isinstance(audio, _torch.Tensor):
                    wav_tensor = audio
                elif isinstance(audio, list) and audio:
                    tensors = [t for t in audio if isinstance(t, _torch.Tensor)]
                    if tensors:
                        try:
                            wav_tensor = _torch.cat(tensors, dim=-1)
                        except Exception:
                            wav_tensor = tensors[-1]
                if wav_tensor is not None and wav_tensor.numel() > 0:
                    sr_val = int(sr.item()) if isinstance(sr, _torch.Tensor) else int(sr or 24000)
                    out_path = Path(f"/tmp/personaplex_sanity_req{i}.wav")
                    # Raw float32 PCM dump — skip scipy/torchaudio to keep deps light.
                    arr = wav_tensor.detach().to(dtype=_torch.float32, device="cpu").reshape(-1).numpy()
                    # Normalize to int16 PCM WAV by hand.
                    import struct
                    import wave

                    peak = float(max(abs(arr.max()), abs(arr.min()), 1e-9))
                    scale = 32767.0 / peak if peak > 1.0 else 32767.0
                    pcm = (arr * scale).clip(-32768, 32767).astype("int16")
                    with wave.open(str(out_path), "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(sr_val)
                        wf.writeframes(struct.pack(f"<{len(pcm)}h", *pcm.tolist()))
                    dur_s = wav_tensor.shape[-1] / sr_val
                    print(f"        saved {out_path}  samples={wav_tensor.shape[-1]}  "
                          f"sr={sr_val}  dur={dur_s:.3f}s  peak={peak:.4f}")
                    saved_wav_paths.append(str(out_path))
                else:
                    print("        [warn] no audio tensor in multimodal_output")
        except Exception as _e:
            print(f"        [warn] failed to save audio: {_e!r}")

    try:
        omni.close()
        print("\n[6] omni.close() clean")
    except Exception as e:
        print(f"\n[6] omni.close() FAILED: {e!r}")
        return 4

    print()
    print("=" * 70)
    print("OK — end-to-end generate() path green "
          f"({N_FRAMES_SMOKE} frames in {elapsed:.1f}s).")
    if saved_wav_paths:
        print("Saved waveform(s):")
        for p in saved_wav_paths:
            print(f"  {p}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
