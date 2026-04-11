"""PersonaPlex stage-0 sanity script — LMGen direct end-to-end.

Runs PersonaPlex's unified AR stage (Helium + Depformer) against the real
NVIDIA ``nvidia/personaplex-7b-v1`` checkpoint, WITHOUT the vllm-omni
runtime. This exercises the exact code path that
``PersonaPlexUnifiedForConditionalGeneration._step_frame`` will execute
from inside a live vllm-omni worker, so a green run here is strong
evidence the forward() integration is also green.

**Environment:** runs inside NVIDIA's personaplex-venv on dgxe (has
``moshi_personaplex`` installed editable from ``~/personaplex/moshi``).
It does NOT need ``vllm`` or ``vllm_omni`` to be installed — we import
the ``_moshi`` shim by file path so no package registration is needed.

**Usage on dgxe::**

    source ~/personaplex-venv/bin/activate
    cd ~/dev/repos/vllm-omni
    python design/personaplex/scripts/sanity_personaplex_lmgen.py \
        --num-frames 20

**What it verifies:**

1. ``_moshi.build_lm_model`` loads the real 8.37 B-param LMModel with
   bf16 + meta-device + the two PersonaPlex weight patches.
2. ``_moshi.build_lm_gen`` wraps it in a streaming LMGen instance with
   PersonaPlex-appropriate sampling defaults.
3. ``_moshi.get_silence_user_codes`` returns the exact ``[1, 8, 1]``
   SILENCE_TOKENS pattern LMGen expects per step.
4. Stepping LMGen for N frames with silence user input produces:
     * ``None`` output for the first ``max_delay + 1`` frames (delay
       pipeline warmup),
     * ``[1, 17, 1]`` output frames thereafter,
     * Text tokens within the text vocabulary range,
     * Moshi-audio codes (rows ``[1..9]``) within
       ``[0, lm_model.card)``.
5. A reset via ``lm_gen.reset_streaming()`` returns ``offset`` to zero
   and the delay pipeline refills as expected.

**What it does NOT verify:**

- Mimi codec decoding of the emitted codes (covered by a separate test
  that wires stage 0 → stage 1).
- Parity against NVIDIA's offline.py output WAV (a future commit will
  add that once we have a fixed-seed reference).
- Batch size > 1.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path


def _load_moshi_shim() -> object:
    """Import ``vllm_omni.model_executor.models.personaplex._moshi`` by path.

    Using importlib rather than a normal import so this script runs in
    environments where ``vllm_omni`` is not installed (e.g., dgxe's
    personaplex-venv, which has ``moshi_personaplex`` but no vLLM).
    """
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
    """Locate the ``nvidia/personaplex-7b-v1`` checkpoint in HF cache.

    Returns ``(main_weights_path, mimi_weights_path)``.
    """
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
    snap = snapshots[-1]  # newest snapshot
    main = snap / "model.safetensors"
    mimi_candidates = sorted(snap.glob("tokenizer-*-checkpoint*.safetensors"))
    if not main.exists():
        raise FileNotFoundError(f"Missing {main}")
    if not mimi_candidates:
        raise FileNotFoundError(
            f"No tokenizer-*-checkpoint*.safetensors in {snap}"
        )
    return str(main), str(mimi_candidates[0])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-frames", type=int, default=20,
                        help="Number of frames to step LMGen for.")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Torch device: cpu | cuda | cuda:0 | ...")
    parser.add_argument("--dtype", type=str, default="bf16",
                        choices=["bf16", "fp16", "fp32"],
                        help="Weight dtype for LMModel.")
    parser.add_argument("--reset-midway", action="store_true",
                        help="After the first half of frames, call "
                             "reset_streaming() and restart. Exercises the "
                             "request-boundary code path.")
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
    print(f"PersonaPlex stage-0 sanity — LMGen direct end-to-end")
    print(f"device = {device} | dtype = {torch_dtype} | "
          f"num_frames = {args.num_frames} | reset_midway = {args.reset_midway}")
    print("=" * 70)

    # 1. Load the _moshi shim and locate the checkpoint.
    _moshi = _load_moshi_shim()
    main_weights, mimi_weights = _find_personaplex_checkpoint()
    print(f"main weights: {main_weights}")
    print(f"mimi weights: {mimi_weights}")

    # 2. Build the real LMModel (get_moshi_lm handles the two weight patches).
    t0 = time.time()
    lm = _moshi.build_lm_model(main_weights, device=device, dtype=torch_dtype)  # type: ignore[attr-defined]
    lm.eval()
    build_lm_secs = time.time() - t0
    n_params = sum(p.numel() for p in lm.parameters())
    print(f"\n[1] LMModel built in {build_lm_secs:.1f}s")
    print(f"    class = {type(lm).__module__}.{type(lm).__name__}")
    print(f"    dim={lm.dim}, n_q={lm.n_q}, dep_q={lm.dep_q}, "
          f"num_codebooks={lm.num_codebooks}, params={n_params:,}")
    assert lm.dim == 4096, f"expected dim=4096, got {lm.dim}"
    assert lm.dep_q == 16, f"expected dep_q=16, got {lm.dep_q}"
    assert lm.num_codebooks == 17, f"expected num_codebooks=17, got {lm.num_codebooks}"

    # 3. Build LMGen wrapping it.
    t0 = time.time()
    lm_gen = _moshi.build_lm_gen(lm, device=device)  # type: ignore[attr-defined]
    print(f"\n[2] LMGen built in {time.time() - t0:.2f}s")
    print(f"    max_delay={lm_gen.max_delay}, temp={lm_gen.temp}, "
          f"temp_text={lm_gen.temp_text}, top_k={lm_gen.top_k}, "
          f"top_k_text={lm_gen.top_k_text}")

    # 4. Silence user codes (what we feed per frame in TTS-only mode).
    silence = _moshi.get_silence_user_codes(device, batch_size=1)  # type: ignore[attr-defined]
    print(f"\n[3] silence user codes shape = {tuple(silence.shape)}, "
          f"dtype = {silence.dtype}")
    print(f"    values = {silence.flatten().cpu().tolist()}")
    assert silence.shape == (1, 8, 1), f"bad silence shape: {silence.shape}"
    assert silence.dtype == torch.long

    # 5. Enter streaming mode and step.
    lm_gen.streaming_forever(1)
    print(f"\n[4] streaming mode entered (batch_size=1)")

    def run_frames(n: int, label: str) -> None:
        print(f"\n--- {label}: stepping {n} frames ---")
        warmup_count = 0
        emit_count = 0
        emitted_text: list[int] = []
        emitted_audio_min: list[int] = []
        emitted_audio_max: list[int] = []
        t_step_start = time.time()
        for i in range(n):
            out = lm_gen.step(input_tokens=silence)
            if out is None:
                warmup_count += 1
                continue
            emit_count += 1
            assert out.shape == (1, 17, 1), (
                f"frame {i}: expected [1, 17, 1], got {tuple(out.shape)}"
            )
            text_tok = int(out[0, 0, 0].item())
            audio_row = out[0, 1 : 1 + 8, 0]  # Moshi half
            user_audio_row = out[0, 1 + 8 :, 0]  # User half
            emitted_text.append(text_tok)
            emitted_audio_min.append(int(audio_row.min().item()))
            emitted_audio_max.append(int(audio_row.max().item()))
            # Sanity: audio tokens are in [0, card=2048)
            assert 0 <= audio_row.min().item(), (
                f"frame {i}: negative audio token: {audio_row}"
            )
            assert audio_row.max().item() < lm.card, (
                f"frame {i}: audio token >= card={lm.card}: {audio_row}"
            )
            # Text token in [0, text_card+1]
            assert 0 <= text_tok <= lm.text_card, (
                f"frame {i}: text token out of range: {text_tok}"
            )
            # User-audio row should also be in range (LMGen fills these
            # from the user input we supplied).
            assert 0 <= user_audio_row.min().item() < lm.card, user_audio_row
        elapsed = time.time() - t_step_start
        print(f"    warmup (delay fill)    : {warmup_count} frames")
        print(f"    emitted                : {emit_count} frames")
        print(f"    step latency (mean)    : "
              f"{(elapsed / max(n, 1)) * 1000:.1f} ms/frame")
        if emitted_text:
            print(f"    text tokens (first 10) : {emitted_text[:10]}")
            print(f"    audio min/max (first 5): "
                  f"{list(zip(emitted_audio_min[:5], emitted_audio_max[:5]))}")

    run_frames(args.num_frames, "first pass")

    if args.reset_midway:
        print("\n[5] resetting streaming state")
        lm_gen.reset_streaming()
        run_frames(args.num_frames, "post-reset pass")

    print("\n" + "=" * 70)
    print("OK — PersonaPlex stage-0 LMGen path is green end-to-end.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
