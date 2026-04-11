"""PersonaPlex stage-0 → stage-1 chain sanity — real checkpoint, end-to-end.

Extends ``sanity_personaplex_lmgen.py`` by taking the 8-codebook Moshi-audio
rows that LMGen emits per frame, stacking them into a ``[1, 8, T]`` tensor,
and running them through NVIDIA's Mimi codec decoder via
``_moshi.build_mimi_codec``. This is the first test that exercises the full
PersonaPlex stack against the real ``nvidia/personaplex-7b-v1`` checkpoint:

    silence user codes → LMGen.step (Helium + Depformer × 16)
                       → Moshi-audio codes [B, 8, 1]
                       → stack over N frames → [B, 8, N]
                       → MimiModel.decode → waveform [B, 1, samples]

**Environment:** runs inside NVIDIA's personaplex-venv on dgxe. Does NOT
need ``vllm`` or ``vllm_omni`` to be installed — we import ``_moshi`` by
file path so no package registration is needed.

**Usage on dgxe::**

    source ~/personaplex-venv/bin/activate
    cd ~/dev/repos/vllm-omni
    python design/personaplex/scripts/sanity_personaplex_stage01_chain.py \
        --num-frames 40 --device cpu --save-wav /tmp/personaplex_sanity.wav

**What it verifies (in addition to the stage-0 sanity script):**

1. ``_moshi.build_mimi_codec`` loads the real PersonaPlex Mimi codec with
   ``num_codebooks_decode=8`` against the ``tokenizer-*-checkpoint*.safetensors``
   weights sitting next to ``model.safetensors``.
2. ``MimiModel.decode`` accepts a ``[B=1, Q=8, T]`` long tensor of Moshi-audio
   codes produced by LMGen and returns a finite float waveform of the
   expected shape (roughly ``T * sample_rate / frame_rate`` samples at 24 kHz
   / 12.5 Hz → 1920 samples per frame).
3. The waveform is finite and within a reasonable amplitude range
   (``|x| ≤ ~2`` — we don't assert ``≤ 1`` because silence prompts can
   produce slightly larger transients on untrained user-audio input).
4. Optionally writes the waveform to a 16-bit PCM WAV for manual listening,
   using only the stdlib ``wave`` module (no soundfile dependency).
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
    repo_root = Path(__file__).resolve().parents[3]  # .../vllm-omni/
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
            f"PersonaPlex checkpoint not found under {snapshots_root}. "
            f"Download via ``hf download nvidia/personaplex-7b-v1`` first."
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


def _save_wav_pcm16(path: str, waveform_1d, sample_rate: int) -> None:
    """Write a mono float waveform to 16-bit PCM WAV via the stdlib."""
    import numpy as np
    import torch

    x = waveform_1d.detach().to(device="cpu", dtype=torch.float32).numpy()
    # Clamp to [-1, 1] and convert to int16
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-frames", type=int, default=20,
                        help="Number of frames to step LMGen for.")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Torch device: cpu | cuda | cuda:0 | ...")
    parser.add_argument("--dtype", type=str, default="bf16",
                        choices=["bf16", "fp16", "fp32"],
                        help="Weight dtype for LMModel.")
    parser.add_argument("--save-wav", type=str, default=None,
                        help="Optional path to write a 16-bit PCM WAV of the "
                             "decoded waveform (stdlib ``wave``, no extra deps).")
    args = parser.parse_args()

    import torch

    if args.dtype == "bf16":
        torch_dtype = torch.bfloat16
    elif args.dtype == "fp16":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32
    device = torch.device(args.device)

    print("=" * 70)
    print(f"PersonaPlex stage 0 → 1 chain sanity")
    print(f"device = {device} | dtype = {torch_dtype} | "
          f"num_frames = {args.num_frames}")
    print("=" * 70)

    _moshi = _load_moshi_shim()
    main_weights, mimi_weights = _find_personaplex_checkpoint()
    print(f"main weights: {main_weights}")
    print(f"mimi weights: {mimi_weights}")

    # -- Stage 0: LMModel + LMGen -------------------------------------------
    t0 = time.time()
    lm = _moshi.build_lm_model(main_weights, device=device, dtype=torch_dtype)  # type: ignore[attr-defined]
    lm.eval()
    print(f"\n[1] LMModel built in {time.time() - t0:.1f}s "
          f"(dim={lm.dim}, dep_q={lm.dep_q}, num_codebooks={lm.num_codebooks})")

    lm_gen = _moshi.build_lm_gen(lm, device=device)  # type: ignore[attr-defined]
    print(f"[2] LMGen built (max_delay={lm_gen.max_delay})")

    # -- Stage 1: Mimi codec ------------------------------------------------
    t0 = time.time()
    codec = _moshi.build_mimi_codec(  # type: ignore[attr-defined]
        mimi_weights, device=device, num_codebooks_decode=8,
    )
    codec.eval()
    sample_rate = int(codec.sample_rate)
    frame_rate = float(codec.frame_rate)
    print(f"[3] Mimi codec built in {time.time() - t0:.1f}s "
          f"(sr={sample_rate}, frame_rate={frame_rate}, "
          f"num_codebooks={codec.num_codebooks})")

    # -- Run stage 0 to collect N frames of Moshi audio codes ---------------
    silence = _moshi.get_silence_user_codes(device, batch_size=1)  # type: ignore[attr-defined]
    lm_gen.streaming_forever(1)
    print(f"\n[4] streaming mode entered (batch_size=1)")
    print(f"--- stepping {args.num_frames} frames ---")

    emitted_moshi_frames: list[torch.Tensor] = []  # each is [1, 8]
    emitted_text_tokens: list[int] = []
    warmup = 0
    t_step_start = time.time()
    for i in range(args.num_frames):
        out = lm_gen.step(input_tokens=silence)
        if out is None:
            warmup += 1
            continue
        assert out.shape == (1, 17, 1), f"frame {i}: bad shape {tuple(out.shape)}"
        text_tok = int(out[0, 0, 0].item())
        moshi_row = out[0, 1 : 1 + 8, 0]  # [8]
        emitted_text_tokens.append(text_tok)
        emitted_moshi_frames.append(moshi_row.unsqueeze(0))  # [1, 8]
    stage0_elapsed = time.time() - t_step_start
    emit_count = len(emitted_moshi_frames)
    print(f"    warmup frames        : {warmup}")
    print(f"    emitted frames       : {emit_count}")
    print(f"    stage-0 total time   : {stage0_elapsed:.1f}s "
          f"({stage0_elapsed / max(args.num_frames, 1) * 1000:.0f} ms/frame)")
    if emitted_text_tokens:
        print(f"    text tokens (first10): {emitted_text_tokens[:10]}")

    if emit_count == 0:
        print("\nFAIL — no frames emitted past warmup; cannot exercise Mimi decode.")
        return 1

    # Stack into [B=1, Q=8, T=emit_count] long tensor.
    codes_bqt = torch.stack(emitted_moshi_frames, dim=-1).to(
        device=device, dtype=torch.long
    )  # [1, 8, T]
    assert codes_bqt.shape == (1, 8, emit_count), codes_bqt.shape
    print(f"\n[5] stacked codes : shape={tuple(codes_bqt.shape)}, "
          f"min={int(codes_bqt.min())}, max={int(codes_bqt.max())}")
    assert 0 <= int(codes_bqt.min())
    assert int(codes_bqt.max()) < lm.card, (
        f"codes exceed audio card={lm.card}: max={int(codes_bqt.max())}"
    )

    # -- Stage 1: Mimi decode ----------------------------------------------
    print(f"\n[6] running MimiModel.decode on [{codes_bqt.shape[0]}, "
          f"{codes_bqt.shape[1]}, {codes_bqt.shape[2]}] ...")
    t0 = time.time()
    with torch.no_grad():
        wav = codec.decode(codes_bqt)
    if isinstance(wav, tuple):
        wav = wav[0]
    stage1_elapsed = time.time() - t0
    print(f"    mimi decode time     : {stage1_elapsed:.2f}s")
    print(f"    waveform shape       : {tuple(wav.shape)}")
    print(f"    waveform dtype       : {wav.dtype}")

    assert wav.dim() == 3, f"expected [B, 1, samples], got {tuple(wav.shape)}"
    assert wav.shape[0] == 1
    assert wav.shape[1] == 1
    n_samples = wav.shape[2]
    expected_samples = int(round(emit_count * (sample_rate / frame_rate)))
    print(f"    samples              : {n_samples} (expected ≈ {expected_samples})")
    # Mimi's encoder/decoder pair can round-trip ±1-2 samples; allow a
    # generous ±2 × samples-per-frame slack.
    samples_per_frame = int(round(sample_rate / frame_rate))
    slack = 2 * samples_per_frame
    assert abs(n_samples - expected_samples) <= slack, (
        f"sample count off by more than {slack}: got {n_samples}, "
        f"expected ~{expected_samples}"
    )

    # -- Numerical sanity on the waveform -----------------------------------
    wav_f32 = wav.detach().to(dtype=torch.float32, device="cpu")
    assert torch.isfinite(wav_f32).all(), "non-finite samples in decoded waveform"
    wav_1d = wav_f32[0, 0]
    peak = float(wav_1d.abs().max())
    rms = float(torch.sqrt((wav_1d ** 2).mean() + 1e-12))
    print(f"\n[7] waveform stats   : peak={peak:.4f}, rms={rms:.4f}, "
          f"duration={n_samples / sample_rate:.2f}s")
    assert peak < 4.0, f"peak amplitude suspiciously large: {peak}"
    # Silence-prompt decode shouldn't be *exactly* zero — if it is, the
    # codec probably ran on the wrong device or the wrong codes.
    assert peak > 1e-5, f"peak amplitude ≈ 0, decoder produced silence: {peak}"

    if args.save_wav:
        try:
            _save_wav_pcm16(args.save_wav, wav_1d, sample_rate)
            print(f"[8] wrote WAV        : {args.save_wav} "
                  f"({n_samples} samples @ {sample_rate} Hz)")
        except Exception as e:  # pragma: no cover
            print(f"[8] WAV write failed : {e}")

    print("\n" + "=" * 70)
    print("OK — PersonaPlex stage 0 → 1 chain is green end-to-end.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
