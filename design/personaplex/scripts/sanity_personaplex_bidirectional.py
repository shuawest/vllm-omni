"""PersonaPlex bidirectional sanity — WAV in → LMGen → WAV out.

This is the first sanity test that exercises the **full user-audio encode
path** alongside stage 0 + stage 1. Previous scripts only fed NVIDIA's
hardcoded ``SILENCE_TOKENS`` into LMGen; this one encodes real (or
synthesized) user audio through MimiModel and feeds those codes frame-by
-frame into LMGen, closing the loop all the way from input waveform to
output waveform against the real ``nvidia/personaplex-7b-v1`` checkpoint.

Pipeline exercised::

    input WAV (mono, 24 kHz)
        │
        │  mimi_enc.encode(frame [1, 1, 1920])   ← encoder Mimi copy
        ▼
    user audio codes [1, 8, 1] per frame
        │
        │  lm_gen.step(input_tokens=user_codes)  ← Helium + Depformer × 16
        ▼
    tokens [1, 17, 1] per frame
        │   (column 0 = text, columns 1..8 = agent audio, 9..16 = user audio)
        ▼
    agent audio codes [1, 8, 1] per frame
        │
        │  mimi_dec.decode(stacked [1, 8, T])    ← decoder Mimi copy
        ▼
    output WAV (mono, 24 kHz)

**Two Mimi instances.** NVIDIA's ``offline.py`` uses two separate
``MimiModel`` instances (``mimi`` and ``other_mimi``) because the encoder
and decoder sides each carry streaming state (convolution caches, RoPE
positions, etc.) that must not cross-contaminate. We replicate that here.

**No voice prompt / system prompt.** NVIDIA's reference flow injects
voice prompts via ``lm_gen.step_system_prompts`` and text via
``lm_gen.text_prompt_tokens`` before the user audio loop. We skip both
for this sanity test — the goal is to validate the *infrastructure*
(encode → step → decode shapes + device + dtype wiring), not the content
of the model's responses. Expect low-energy / noisy-babble output. Full
parity with a system-prompted reference is a separate script.

**Environment:** runs inside NVIDIA's personaplex-venv on dgxe. Does not
need ``vllm`` or ``vllm_omni`` to be installed — imports the ``_moshi``
shim by file path.

**Usage on dgxe::**

    source ~/personaplex-venv/bin/activate
    cd ~/dev/repos/vllm-omni
    python design/personaplex/scripts/sanity_personaplex_bidirectional.py \
        --duration-sec 2.0 --device cpu --dtype bf16 \
        --output-wav /tmp/personaplex_bidir_out.wav
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
import time
import wave
from pathlib import Path


def _load_moshi_shim() -> object:
    repo_root = Path(__file__).resolve().parents[3]
    shim_path = (
        repo_root
        / "vllm_omni/model_executor/models/personaplex/_moshi/__init__.py"
    )
    if not shim_path.exists():
        raise FileNotFoundError(f"Could not find _moshi shim at {shim_path}")
    spec = importlib.util.spec_from_file_location("_personaplex_moshi", shim_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _find_personaplex_checkpoint() -> tuple[str, str]:
    hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    snapshots_root = hf_cache / "hub/models--nvidia--personaplex-7b-v1/snapshots"
    if not snapshots_root.exists():
        raise FileNotFoundError(
            f"PersonaPlex checkpoint not found under {snapshots_root}."
        )
    snapshots = sorted(snapshots_root.iterdir())
    if not snapshots:
        raise FileNotFoundError(f"No snapshot directories in {snapshots_root}.")
    snap = snapshots[-1]
    main = snap / "model.safetensors"
    mimi_candidates = sorted(snap.glob("tokenizer-*-checkpoint*.safetensors"))
    if not main.exists():
        raise FileNotFoundError(f"Missing {main}")
    if not mimi_candidates:
        raise FileNotFoundError(
            f"No tokenizer-*-checkpoint*.safetensors in {snap}"
        )
    return str(main), str(mimi_candidates[0])


def _synthesize_test_audio(duration_sec: float, sample_rate: int):
    """Synthesize a deterministic stereo-blend test signal (C=1, T).

    Uses a 440 Hz + 660 Hz (A4 + E5) harmonic chirp with a gentle
    exponential amplitude envelope. Picked because:

    * It is deterministic, so runs are reproducible without a fixed seed.
    * It has real spectral content above Mimi's low-freq floor, so the
      encoder produces non-trivial user codes (no ``SILENCE_TOKENS`` short
      circuit).
    * Amplitude is ≈0.2 peak, well below clipping.
    """
    import numpy as np
    n = int(round(duration_sec * sample_rate))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    freq_sweep = 440.0 + 220.0 * (t / max(duration_sec, 1e-6))  # 440 → 660 Hz
    signal = (
        0.15 * np.sin(2.0 * math.pi * freq_sweep * t)
        + 0.08 * np.sin(2.0 * math.pi * 660.0 * t)
    )
    envelope = 0.5 * (1.0 - np.cos(2.0 * math.pi * np.clip(t / duration_sec, 0, 1)))
    signal = (signal * envelope).astype(np.float32)
    return signal[None, :]  # (1, T) — mono


def _save_wav_pcm16(path: str, waveform_1d, sample_rate: int) -> None:
    import numpy as np
    import torch

    if isinstance(waveform_1d, torch.Tensor):
        x = waveform_1d.detach().to(device="cpu", dtype=torch.float32).numpy()
    else:
        x = np.asarray(waveform_1d, dtype=np.float32)
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-wav", type=str, default=None,
                        help="Optional path to an input WAV file. If omitted, "
                             "a deterministic 440→660 Hz tone is synthesized.")
    parser.add_argument("--duration-sec", type=float, default=2.0,
                        help="Duration of the synthesized input tone in seconds "
                             "(ignored when --input-wav is provided).")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--dtype", type=str, default="bf16",
                        choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--output-wav", type=str, default=None,
                        help="Optional path to write the decoded agent waveform.")
    parser.add_argument("--input-wav-save", type=str, default=None,
                        help="Optional path to save the synthesized input (useful "
                             "when --input-wav is not provided).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Torch RNG seed for reproducible sampling.")
    args = parser.parse_args()

    import numpy as np
    import torch

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    device = torch.device(args.device)

    print("=" * 70)
    print("PersonaPlex bidirectional sanity")
    print(f"device={device} | dtype={torch_dtype} | seed={args.seed}")
    print("=" * 70)

    _moshi = _load_moshi_shim()
    main_weights, mimi_weights = _find_personaplex_checkpoint()
    print(f"main weights: {main_weights}")
    print(f"mimi weights: {mimi_weights}")

    # -- Build stage-0 LMModel + LMGen --------------------------------------
    t0 = time.time()
    lm = _moshi.build_lm_model(main_weights, device=device, dtype=torch_dtype)  # type: ignore[attr-defined]
    lm.eval()
    print(f"\n[1] LMModel built in {time.time() - t0:.1f}s "
          f"(dim={lm.dim}, dep_q={lm.dep_q}, num_codebooks={lm.num_codebooks})")

    lm_gen = _moshi.build_lm_gen(lm, device=device)  # type: ignore[attr-defined]
    print(f"[2] LMGen built (max_delay={lm_gen.max_delay})")

    # -- Build TWO Mimi instances ------------------------------------------
    # Mirror NVIDIA offline.py: one for the encoder side (consumes user WAV),
    # one for the decoder side (emits agent WAV). Streaming state stays
    # separate so the encoder/decoder conv caches never cross-contaminate.
    t0 = time.time()
    mimi_enc = _moshi.build_mimi_codec(mimi_weights, device=device, num_codebooks_decode=8)  # type: ignore[attr-defined]
    mimi_dec = _moshi.build_mimi_codec(mimi_weights, device=device, num_codebooks_decode=8)  # type: ignore[attr-defined]
    mimi_enc.eval()
    mimi_dec.eval()
    sample_rate = int(mimi_enc.sample_rate)
    frame_rate = float(mimi_enc.frame_rate)
    frame_size = int(sample_rate / frame_rate)
    print(f"[3] Mimi enc/dec built in {time.time() - t0:.1f}s "
          f"(sr={sample_rate}, frame_rate={frame_rate}, frame_size={frame_size})")

    # -- Prepare input waveform --------------------------------------------
    if args.input_wav is not None:
        print(f"\n[4] loading input WAV: {args.input_wav}")
        waveform_ct = _moshi.load_audio_file(args.input_wav, sample_rate=sample_rate)  # type: ignore[attr-defined]
    else:
        print(f"\n[4] synthesizing {args.duration_sec:.2f}s tone @ {sample_rate} Hz")
        waveform_ct = _synthesize_test_audio(args.duration_sec, sample_rate)

    total_samples = int(waveform_ct.shape[-1])
    duration_actual = total_samples / sample_rate
    print(f"    input shape = {waveform_ct.shape}  ({duration_actual:.2f}s)")

    if args.input_wav_save:
        _save_wav_pcm16(args.input_wav_save, waveform_ct[0], sample_rate)
        print(f"    saved input WAV → {args.input_wav_save}")

    # -- Enter streaming mode on all three streaming modules ---------------
    mimi_enc.streaming_forever(1)
    mimi_dec.streaming_forever(1)
    lm_gen.streaming_forever(1)
    print(f"[5] streaming mode entered (B=1) on mimi_enc, mimi_dec, lm_gen")

    # -- Drive the bidirectional loop --------------------------------------
    # Iterate the input waveform in frame-sized chunks via the shim
    # generator, feed each [1, 8, 1] into LMGen, decode the emitted agent
    # audio codes column-by-column via mimi_dec.
    print(f"\n[6] running encode → LMGen → decode loop ...")
    emitted_pcm_frames: list[torch.Tensor] = []
    emitted_text_tokens: list[int] = []
    n_warmup = 0
    n_user_frames = 0
    n_emitted = 0

    t_loop_start = time.time()
    user_code_iter = _moshi.iter_user_audio_codes(  # type: ignore[attr-defined]
        mimi_enc, waveform_ct, sample_rate=sample_rate,
    )

    with torch.no_grad():
        for user_codes in user_code_iter:
            n_user_frames += 1
            assert user_codes.shape == (1, 8, 1), (
                f"frame {n_user_frames}: bad user code shape {tuple(user_codes.shape)}"
            )
            tokens = lm_gen.step(input_tokens=user_codes.to(device=device))
            if tokens is None:
                n_warmup += 1
                continue
            assert tokens.shape == (1, 17, 1), (
                f"frame {n_user_frames}: bad LMGen output shape {tuple(tokens.shape)}"
            )
            text_tok = int(tokens[0, 0, 0].item())
            emitted_text_tokens.append(text_tok)
            # Decode agent audio frame (rows 1..8) via mimi_dec. Streaming
            # state is maintained so successive frames concatenate cleanly.
            agent_codes = tokens[:, 1 : 1 + 8]  # [1, 8, 1]
            pcm_frame = mimi_dec.decode(agent_codes)  # [1, 1, frame_size]
            if isinstance(pcm_frame, tuple):
                pcm_frame = pcm_frame[0]
            emitted_pcm_frames.append(pcm_frame[0, 0].detach().to(device="cpu", dtype=torch.float32))
            n_emitted += 1

    loop_elapsed = time.time() - t_loop_start
    print(f"    user frames         : {n_user_frames}")
    print(f"    warmup              : {n_warmup}")
    print(f"    emitted             : {n_emitted}")
    print(f"    loop time           : {loop_elapsed:.1f}s "
          f"({loop_elapsed / max(n_user_frames, 1) * 1000:.0f} ms/frame)")
    if emitted_text_tokens:
        print(f"    text tokens (first10): {emitted_text_tokens[:10]}")

    if n_emitted == 0:
        print("\nFAIL — no frames emitted.")
        return 1

    # -- Concatenate and validate the output waveform ----------------------
    output_pcm = torch.cat(emitted_pcm_frames, dim=-1)  # [T]
    assert torch.isfinite(output_pcm).all(), "non-finite samples in output"
    expected_samples = n_emitted * frame_size
    assert output_pcm.numel() == expected_samples, (
        f"sample count mismatch: got {output_pcm.numel()}, expected {expected_samples}"
    )
    peak = float(output_pcm.abs().max())
    rms = float(torch.sqrt((output_pcm ** 2).mean() + 1e-12))
    print(f"\n[7] output waveform  : {output_pcm.numel()} samples "
          f"({output_pcm.numel() / sample_rate:.2f}s)")
    print(f"    peak={peak:.4f}  rms={rms:.4f}")
    assert peak < 4.0, f"peak too large: {peak}"
    assert peak > 1e-5, f"peak ~ 0, decoder produced silence: {peak}"

    if args.output_wav:
        _save_wav_pcm16(args.output_wav, output_pcm, sample_rate)
        print(f"[8] wrote WAV        : {args.output_wav}")

    print("\n" + "=" * 70)
    print("OK — PersonaPlex bidirectional path is green end-to-end.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
