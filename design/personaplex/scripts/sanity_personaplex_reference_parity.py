"""PersonaPlex reference-parity sanity — mirrors NVIDIA's ``offline.py``.

This is the first sanity script that exercises the **full prompt phase**
of PersonaPlex: system text prompt + voice prompt + user audio streaming.
It mirrors ``~/personaplex/moshi/moshi/offline.py`` end-to-end against
the real ``nvidia/personaplex-7b-v1`` checkpoint and writes both a WAV
and a JSON token dump that can be diffed against a NVIDIA reference run.

Pipeline exercised::

    voice prompt WAV (agent side)
        │
        │  lm_gen.load_voice_prompt(voice.pt)
        ▼
    text prompt ("<system> ... <system>")
        │
        │  lm_gen.text_prompt_tokens = tokenizer.encode(...)
        ▼
    lm_gen.step_system_prompts(mimi_enc)          ← prompt phase
        │
    user audio WAV (24 kHz mono)
        │
        │  iter_user_audio_codes(mimi_enc, waveform)
        ▼
    lm_gen.step(input_tokens=user_codes)          ← streaming phase
        │
        │  tokens[:, 1:9]  (agent audio cols)
        ▼
    mimi_dec.decode → per-frame PCM
        │
        ▼
    concatenated 24 kHz mono WAV + text token JSON

Relative to ``sanity_personaplex_bidirectional.py``, the new pieces are:

1. SentencePiece tokenizer loaded from
   ``tokenizer_spm_32k_3.model`` in the checkpoint snapshot.
2. ``lm_gen.text_prompt_tokens`` assigned from the encoded text prompt
   wrapped in ``<system> ... <system>`` tags (matches ``offline.py``
   ``wrap_with_system_tags``).
3. ``lm_gen.load_voice_prompt(voice_path)`` called with a ``.pt`` voice
   prompt from ``voices/`` inside the PersonaPlex snapshot.
4. ``lm_gen.step_system_prompts(mimi_enc)`` called after reset to drive
   the text+voice preamble through the LM.
5. A 4-iteration warmup loop to prime streaming state / CUDA graphs.
6. Text tokens emitted per frame are decoded back via SentencePiece and
   written to JSON alongside the WAV, so reference output can be
   eyeballed for intelligibility without waiting on audio playback.

**Two Mimi instances.** Same split as the bidirectional sanity —
``mimi_enc`` handles user audio encode + voice-prompt encode,
``mimi_dec`` handles agent audio decode. Streaming state stays
separate.

**Environment:** runs in the vllm-omni dev venv on dgxe or in NVIDIA's
personaplex-venv. Does not depend on ``vllm`` or ``vllm_omni`` being
installed — imports the ``_moshi`` shim by file path.

**Usage on dgxe::**

    source ~/vllm-omni-venv/bin/activate
    cd ~/dev/repos/vllm-omni
    CUDA_VISIBLE_DEVICES="" \
    python design/personaplex/scripts/sanity_personaplex_reference_parity.py \
        --duration-sec 2.0 --device cpu --dtype bf16 \
        --voice NATM1.pt \
        --text-prompt "You are a wise and friendly teacher." \
        --output-wav /tmp/personaplex_ref_out.wav \
        --output-text /tmp/personaplex_ref_out.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
import wave
from pathlib import Path
from typing import Any


def _load_moshi_shim() -> Any:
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


def _find_personaplex_snapshot() -> Path:
    hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    snapshots_root = hf_cache / "hub/models--nvidia--personaplex-7b-v1/snapshots"
    if not snapshots_root.exists():
        raise FileNotFoundError(
            f"PersonaPlex checkpoint not found under {snapshots_root}."
        )
    snapshots = sorted(snapshots_root.iterdir())
    if not snapshots:
        raise FileNotFoundError(f"No snapshot directories in {snapshots_root}.")
    return snapshots[-1]


def _find_checkpoint_files(snap: Path) -> tuple[str, str, str, Path]:
    main = snap / "model.safetensors"
    if not main.exists():
        raise FileNotFoundError(f"Missing {main}")
    mimi_candidates = sorted(snap.glob("tokenizer-*-checkpoint*.safetensors"))
    if not mimi_candidates:
        raise FileNotFoundError(f"No Mimi tokenizer checkpoint in {snap}")
    spm_candidates = sorted(snap.glob("tokenizer_spm_*.model"))
    if not spm_candidates:
        raise FileNotFoundError(f"No SentencePiece tokenizer in {snap}")
    voices_dir = snap / "voices"
    if not voices_dir.exists():
        raise FileNotFoundError(f"No voices/ directory in {snap}")
    return str(main), str(mimi_candidates[0]), str(spm_candidates[0]), voices_dir


def _synthesize_test_audio(duration_sec: float, sample_rate: int):
    """Deterministic 440→660 Hz chirp (same as bidirectional sanity)."""
    import numpy as np
    n = int(round(duration_sec * sample_rate))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    freq_sweep = 440.0 + 220.0 * (t / max(duration_sec, 1e-6))
    signal = (
        0.15 * np.sin(2.0 * math.pi * freq_sweep * t)
        + 0.08 * np.sin(2.0 * math.pi * 660.0 * t)
    )
    envelope = 0.5 * (1.0 - np.cos(2.0 * math.pi * np.clip(t / duration_sec, 0, 1)))
    signal = (signal * envelope).astype(np.float32)
    return signal[None, :]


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


def _wrap_with_system_tags(text: str) -> str:
    """Match NVIDIA ``offline.py`` ``wrap_with_system_tags``."""
    cleaned = text.strip()
    if cleaned.startswith("<system>") and cleaned.endswith("<system>"):
        return cleaned
    return f"<system> {cleaned} <system>"


def _warmup(mimi_enc, mimi_dec, lm_gen, device, frame_size, *, n_iters: int = 4) -> None:
    """Mirror NVIDIA ``offline.warmup``: 4 × [encode(zeros) → step → decode]."""
    import torch
    for _ in range(n_iters):
        chunk = torch.zeros(1, 1, frame_size, dtype=torch.float32, device=device)
        codes = mimi_enc.encode(chunk)
        _ = mimi_dec.encode(chunk)  # keep other_mimi streaming state parallel
        for c in range(codes.shape[-1]):
            tokens = lm_gen.step(codes[:, :, c : c + 1])
            if tokens is None:
                continue
            _ = mimi_enc.decode(tokens[:, 1:9])
            _ = mimi_dec.decode(tokens[:, 1:9])
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _decode_text_token(tokenizer, text_tok: int) -> str:
    """Match ``offline.py`` text-token logging."""
    if text_tok in (0, 3):
        table = ["EPAD", "BOS", "EOS", "PAD"]
        return table[text_tok]
    piece = tokenizer.id_to_piece(int(text_tok))
    return piece.replace("\u2581", " ")  # SentencePiece ▁ → space


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-wav", type=str, default=None)
    parser.add_argument("--duration-sec", type=float, default=2.0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--dtype", type=str, default="bf16",
                        choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--voice", type=str, default="NATM1.pt",
                        help="Voice prompt basename inside voices/ (e.g. NATM1.pt)")
    parser.add_argument("--text-prompt", type=str,
                        default="You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way.")
    parser.add_argument("--output-wav", type=str, default=None)
    parser.add_argument("--output-text", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    # Sampling controls — mirror offline.py defaults
    parser.add_argument("--temp-audio", type=float, default=0.8)
    parser.add_argument("--temp-text", type=float, default=0.7)
    parser.add_argument("--topk-audio", type=int, default=250)
    parser.add_argument("--topk-text", type=int, default=25)
    parser.add_argument("--greedy", action="store_true",
                        help="Disable sampling (deterministic, mostly for parity checks).")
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
    print("PersonaPlex reference-parity sanity (mirrors offline.py)")
    print(f"device={device} | dtype={torch_dtype} | seed={args.seed} | "
          f"greedy={args.greedy}")
    print("=" * 70)

    _moshi = _load_moshi_shim()
    snap = _find_personaplex_snapshot()
    main_weights, mimi_weights, spm_path, voices_dir = _find_checkpoint_files(snap)
    voice_path = voices_dir / args.voice
    if not voice_path.exists():
        raise FileNotFoundError(
            f"Voice prompt '{args.voice}' not found in {voices_dir}. "
            f"Available: {sorted(p.name for p in voices_dir.glob('*.pt'))}"
        )
    print(f"snapshot    : {snap}")
    print(f"lm weights  : {main_weights}")
    print(f"mimi weights: {mimi_weights}")
    print(f"spm tokenizer: {spm_path}")
    print(f"voice prompt: {voice_path}")

    # -- Tokenizer ---------------------------------------------------------
    try:
        import sentencepiece as spm
    except ImportError as e:
        raise ImportError(
            "sentencepiece is required for the reference parity script. "
            "Install with: pip install sentencepiece"
        ) from e
    tokenizer = spm.SentencePieceProcessor(spm_path)
    print(f"\n[1] tokenizer loaded (vocab={tokenizer.get_piece_size()})")

    # -- Stage 0 LMModel + LMGen ------------------------------------------
    t0 = time.time()
    lm = _moshi.build_lm_model(main_weights, device=device, dtype=torch_dtype)
    lm.eval()
    print(f"[2] LMModel built in {time.time() - t0:.1f}s "
          f"(dim={lm.dim}, dep_q={lm.dep_q}, num_codebooks={lm.num_codebooks})")

    # Note: pass audio_silence_frame_cnt spacer the same way offline.py does.
    frame_rate_est = 12.5
    lm_gen = _moshi.build_lm_gen(
        lm,
        device=device,
        use_sampling=not args.greedy,
        temp=args.temp_audio,
        temp_text=args.temp_text,
        top_k=args.topk_audio,
        top_k_text=args.topk_text,
        audio_silence_frame_cnt=int(0.5 * frame_rate_est),
    )
    print(f"[3] LMGen built (max_delay={lm_gen.max_delay})")

    # -- Two Mimi instances ------------------------------------------------
    t0 = time.time()
    mimi_enc = _moshi.build_mimi_codec(mimi_weights, device=device, num_codebooks_decode=8)
    mimi_dec = _moshi.build_mimi_codec(mimi_weights, device=device, num_codebooks_decode=8)
    mimi_enc.eval()
    mimi_dec.eval()
    sample_rate = int(mimi_enc.sample_rate)
    frame_rate = float(mimi_enc.frame_rate)
    frame_size = int(sample_rate / frame_rate)
    print(f"[4] Mimi enc/dec built in {time.time() - t0:.1f}s "
          f"(sr={sample_rate}, frame_rate={frame_rate}, frame_size={frame_size})")

    # -- Streaming mode on everything --------------------------------------
    mimi_enc.streaming_forever(1)
    mimi_dec.streaming_forever(1)
    lm_gen.streaming_forever(1)
    print(f"[5] streaming mode entered on mimi_enc, mimi_dec, lm_gen")

    # -- Warmup ------------------------------------------------------------
    t0 = time.time()
    _warmup(mimi_enc, mimi_dec, lm_gen, device, frame_size, n_iters=4)
    print(f"[6] warmup done in {time.time() - t0:.1f}s")

    # -- Prompt phase ------------------------------------------------------
    # 1. Text prompt
    wrapped = _wrap_with_system_tags(args.text_prompt)
    text_prompt_tokens = tokenizer.encode(wrapped)
    lm_gen.text_prompt_tokens = text_prompt_tokens
    print(f"\n[7] text prompt (wrapped): {wrapped!r}")
    print(f"    encoded to {len(text_prompt_tokens)} tokens "
          f"(first8={text_prompt_tokens[:8]})")

    # 2. Voice prompt. ``.pt`` files contain pre-encoded embeddings;
    # anything else is treated as an audio file. Matches offline.py.
    #
    # NVIDIA's ``load_voice_prompt_embeddings`` calls ``torch.load`` without
    # a ``map_location`` argument, so a .pt saved on GPU cannot load on a
    # CPU-only run. We monkey-patch ``torch.load`` for the duration of the
    # call to force CPU mapping. Harmless on GPU runs — ``map_location``
    # defaults to CPU only triggers when the saved device is unavailable.
    if str(voice_path).endswith(".pt"):
        _orig_load = torch.load
        def _patched_load(f, *a, **kw):
            kw.setdefault("map_location", device)
            return _orig_load(f, *a, **kw)
        torch.load = _patched_load  # type: ignore[assignment]
        try:
            lm_gen.load_voice_prompt_embeddings(str(voice_path))
        finally:
            torch.load = _orig_load  # type: ignore[assignment]
        print(f"[8] voice prompt embeddings loaded: {voice_path.name}")
    else:
        lm_gen.load_voice_prompt(str(voice_path))
        print(f"[8] voice prompt audio loaded: {voice_path.name}")

    # 3. Reset everything, then drive the prompt phase
    mimi_enc.reset_streaming()
    mimi_dec.reset_streaming()
    lm_gen.reset_streaming()
    t0 = time.time()
    lm_gen.step_system_prompts(mimi_enc)
    print(f"[9] step_system_prompts done in {time.time() - t0:.1f}s")
    # mimi_enc must be reset after voice-prompt encode so the user audio
    # stream that follows starts from a clean conv cache (per offline.py).
    mimi_enc.reset_streaming()

    # -- Prepare user audio ------------------------------------------------
    if args.input_wav is not None:
        print(f"\n[10] loading input WAV: {args.input_wav}")
        waveform_ct = _moshi.load_audio_file(args.input_wav, sample_rate=sample_rate)
    else:
        print(f"\n[10] synthesizing {args.duration_sec:.2f}s tone @ {sample_rate} Hz")
        waveform_ct = _synthesize_test_audio(args.duration_sec, sample_rate)

    total_samples = int(waveform_ct.shape[-1])
    print(f"     input shape = {waveform_ct.shape}  "
          f"({total_samples / sample_rate:.2f}s)")

    # -- Streaming phase ---------------------------------------------------
    print(f"\n[11] running encode → LMGen → decode loop ...")
    emitted_pcm_frames: list[torch.Tensor] = []
    emitted_text_tokens: list[int] = []
    emitted_text_pieces: list[str] = []
    n_warmup = 0
    n_user_frames = 0
    n_emitted = 0

    t_loop = time.time()
    user_code_iter = _moshi.iter_user_audio_codes(
        mimi_enc, waveform_ct, sample_rate=sample_rate,
    )
    with torch.no_grad():
        for user_codes in user_code_iter:
            n_user_frames += 1
            assert user_codes.shape == (1, 8, 1)
            tokens = lm_gen.step(input_tokens=user_codes.to(device=device))
            if tokens is None:
                n_warmup += 1
                continue
            assert tokens.shape == (1, 17, 1)
            text_tok = int(tokens[0, 0, 0].item())
            emitted_text_tokens.append(text_tok)
            emitted_text_pieces.append(_decode_text_token(tokenizer, text_tok))
            agent_codes = tokens[:, 1 : 1 + 8]
            pcm_frame = mimi_dec.decode(agent_codes)
            if isinstance(pcm_frame, tuple):
                pcm_frame = pcm_frame[0]
            emitted_pcm_frames.append(
                pcm_frame[0, 0].detach().to(device="cpu", dtype=torch.float32)
            )
            n_emitted += 1

    loop_elapsed = time.time() - t_loop
    print(f"     user frames         : {n_user_frames}")
    print(f"     warmup swallowed    : {n_warmup}")
    print(f"     emitted             : {n_emitted}")
    print(f"     loop time           : {loop_elapsed:.1f}s "
          f"({loop_elapsed / max(n_user_frames, 1) * 1000:.0f} ms/frame)")
    if emitted_text_pieces:
        preview = "".join(emitted_text_pieces[:20]).strip()
        print(f"     text (first20)      : {preview!r}")

    if n_emitted == 0:
        print("\nFAIL — no frames emitted.")
        return 1

    # -- Concatenate + validate output ------------------------------------
    output_pcm = torch.cat(emitted_pcm_frames, dim=-1)
    assert torch.isfinite(output_pcm).all(), "non-finite samples in output"
    expected_samples = n_emitted * frame_size
    assert output_pcm.numel() == expected_samples, (
        f"sample count mismatch: got {output_pcm.numel()}, expected {expected_samples}"
    )
    peak = float(output_pcm.abs().max())
    rms = float(torch.sqrt((output_pcm ** 2).mean() + 1e-12))
    print(f"\n[12] output waveform  : {output_pcm.numel()} samples "
          f"({output_pcm.numel() / sample_rate:.2f}s)")
    print(f"     peak={peak:.4f}  rms={rms:.4f}")
    assert peak < 4.0, f"peak too large: {peak}"
    assert peak > 1e-5, f"peak ~ 0, decoder produced silence: {peak}"

    if args.output_wav:
        _save_wav_pcm16(args.output_wav, output_pcm, sample_rate)
        print(f"[13] wrote WAV         : {args.output_wav}")

    if args.output_text:
        with open(args.output_text, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "text_prompt": wrapped,
                    "voice": voice_path.name,
                    "seed": args.seed,
                    "greedy": args.greedy,
                    "temp_audio": args.temp_audio,
                    "temp_text": args.temp_text,
                    "topk_audio": args.topk_audio,
                    "topk_text": args.topk_text,
                    "n_user_frames": n_user_frames,
                    "n_emitted": n_emitted,
                    "text_tokens": emitted_text_tokens,
                    "text_pieces": emitted_text_pieces,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"[14] wrote text JSON   : {args.output_text}")

    print("\n" + "=" * 70)
    print("OK — PersonaPlex reference-parity path is green end-to-end.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
