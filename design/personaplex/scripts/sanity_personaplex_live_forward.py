"""PersonaPlex live-forward sanity — exercises the real vllm-omni entry point.

Sits between the CPU skeleton unit tests (which stub
``vllm_config`` with a ``SimpleNamespace``) and a full
``AsyncOmniEngine`` boot (which spawns stage workers across
subprocesses and needs a GPU-first vLLM V1 attention backend).

This script:

1. Builds a real ``vllm.config.VllmConfig`` wrapping a real
   ``PersonaPlexConfig`` (the ``PretrainedConfig`` subclass used by
   vllm-omni's model-loading machinery).
2. Instantiates ``PersonaPlexUnifiedForConditionalGeneration`` via its
   proper constructor (``__init__(*, vllm_config=..., prefix="")``).
3. Calls ``preprocess()`` to prime ``runtime_additional_information`` —
   first with a raw waveform frame, then with a pre-encoded codes frame —
   covering the two Case-1/Case-2 paths in one run.
4. Calls ``forward()`` with ``positions=tensor([0])`` (first frame of a
   fresh request) so the model resets streaming state, then again with
   ``positions=tensor([1])`` for the second frame.
5. Asserts the ``OmniOutput`` contract:
   * ``multimodal_outputs["moshi_audio_codes"]`` is a ``[1, 8]`` long
     tensor.
   * ``multimodal_outputs["is_warmup_frame"]`` is a bool.
   * ``next_token_id`` is a ``[1]`` long tensor.
6. Feeds the Stage-0 output into the real
   ``stage_input_processors.personaplex.unified2mimi`` hook to confirm
   that the cross-stage handoff produces the expected
   ``OmniTokensPrompt`` with flattened codebook-major tokens.

**What this does not do:** boot the AsyncOmniEngine multiprocess
stage workers, register us with a vLLM V1 attention backend, or
allocate paged KV cache. PersonaPlex does not use paged KV cache
anyway (its transformer uses NVIDIA's ``StreamingContainer`` state
instead), so the gap between this script and a real engine boot is
essentially the multiprocess stage plumbing and the sampler loop,
neither of which the PersonaPlex model classes own.

**Environment:** runs in the vllm-omni dev venv on dgxe with
``CUDA_VISIBLE_DEVICES=""`` to force CPU. No ``vllm-omni serve``
required. The model weights are real — loading ~8.37 GB of bf16
parameters — so expect ~1 minute of load time on CPU.

Usage::

    source ~/vllm-omni-venv/bin/activate
    cd ~/dev/repos/vllm-omni
    CUDA_VISIBLE_DEVICES="" python \\
        design/personaplex/scripts/sanity_personaplex_live_forward.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path


def _find_personaplex_snapshot() -> str:
    hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    root = hf_cache / "hub/models--nvidia--personaplex-7b-v1/snapshots"
    if not root.exists():
        raise FileNotFoundError(f"No PersonaPlex snapshots at {root}")
    snapshots = sorted(root.iterdir())
    if not snapshots:
        raise FileNotFoundError(f"No snapshot dirs in {root}")
    return str(snapshots[-1])


def _build_vllm_config(model_path: str) -> "object":
    """Construct a minimal ``VllmConfig`` with a real ``PersonaPlexConfig``.

    vLLM's ``ModelConfig.__init__`` runs a lot of validation that requires a
    GPU + HF repo; we sidestep it by allocating the nested config objects
    directly and then attaching them to a ``VllmConfig`` instance. This is
    what vllm-omni's model code actually reads from (``vllm_config.model_config.model``,
    ``vllm_config.model_config.hf_config``, ``vllm_config.device_config.device``)
    so the shape is equivalent to what the real engine would hand us.
    """
    import torch
    from vllm.config import DeviceConfig, VllmConfig

    # Import PersonaPlexConfig via the vllm-omni module so it registers the
    # ``personaplex`` ``model_type`` with the transformers config registry.
    from vllm_omni.model_executor.models.personaplex.configuration_personaplex import (
        PersonaPlexConfig,
    )

    hf_config = PersonaPlexConfig()  # uses dgxe-validated defaults

    # Build a VllmConfig with an explicit CPU DeviceConfig; then attach a
    # lightweight ``model_config`` namespace containing exactly the
    # attributes PersonaPlex code reads. We avoid instantiating the full
    # ``ModelConfig`` (which would try to contact HF and validate tokenizers).
    import types as _types
    vllm_config = VllmConfig(device_config=DeviceConfig(device=torch.device("cpu")))
    vllm_config.model_config = _types.SimpleNamespace(
        model=model_path,
        hf_config=hf_config,
        dtype=torch.bfloat16,
    )
    return vllm_config


def _make_silence_user_codes_frame():
    """Build a ``[1, 8, 1]`` long tensor of PersonaPlex silence tokens."""
    import torch
    SILENCE = [948, 243, 1178, 546, 1736, 1030, 1978, 2008]
    t = torch.tensor(SILENCE, dtype=torch.long).view(1, 8, 1)
    return t


def _synth_raw_waveform_frame(sample_rate: int, frame_size: int):
    """One frame (1920 samples @ 24 kHz) of a 440 Hz tone at 0.1 amplitude."""
    import math
    import numpy as np
    t = np.arange(frame_size, dtype=np.float32) / float(sample_rate)
    signal = 0.1 * np.sin(2.0 * math.pi * 440.0 * t)
    # Shape (1, T) — iter_user_audio_codes accepts (1, T) or (C, T)
    return signal[None, :]


def _make_stage0_wrapper(moshi_audio_codes):
    """Build a fixture matching ``_validate_stage_inputs`` expectations.

    The real processor reads ``stage_list[stage_id].engine_outputs`` which
    is a list of per-request output objects. Each per-request object
    has ``.finished`` and ``.outputs[0].multimodal_output[...]``.

    So the full structure is::

        stage_list[0]
            .engine_outputs[0]                              # request 0
                .finished: bool
                .outputs[0]
                    .multimodal_output["moshi_audio_codes"]
    """
    import types as _types
    request_output = _types.SimpleNamespace(
        finished=True,
        outputs=[
            _types.SimpleNamespace(
                multimodal_output={"moshi_audio_codes": moshi_audio_codes},
            ),
        ],
    )
    stage_wrapper = _types.SimpleNamespace(engine_outputs=[request_output])
    return stage_wrapper


def main() -> int:
    import torch

    print("=" * 70)
    print("PersonaPlex live-forward sanity (real VllmConfig + real model)")
    print("=" * 70)

    model_path = _find_personaplex_snapshot()
    print(f"snapshot    : {model_path}")

    # -- 1. Build config + model ------------------------------------------
    t0 = time.time()
    vllm_config = _build_vllm_config(model_path)
    print(f"[1] VllmConfig built in {time.time() - t0:.2f}s "
          f"(device={vllm_config.device_config.device})")

    from vllm_omni.model_executor.models.personaplex.personaplex_unified import (
        PersonaPlexUnifiedForConditionalGeneration,
    )

    t0 = time.time()
    model = PersonaPlexUnifiedForConditionalGeneration(
        vllm_config=vllm_config, prefix="",
    )
    print(f"[2] Model instantiated in {time.time() - t0:.2f}s "
          f"(lm_kwargs dim={model.lm_kwargs.dim}, dep_q={model.lm_kwargs.dep_q})")

    # -- 2. Trigger lazy real-model load via forward on silence -----------
    # forward() calls _ensure_lm_model_loaded, which hits _moshi.build_lm_model
    # and loads the actual ~8.37 B bf16 safetensors from disk. CPU load time
    # is about 60–90 s on dgxe.
    print("\n[3] first forward() — triggers lazy load of real LMModel + LMGen")
    print("    (this loads ~8.37 GB of bf16 weights; CPU ~60–90s)")

    dummy_input_ids = torch.zeros(1, dtype=torch.long)
    positions0 = torch.tensor([0], dtype=torch.long)

    t0 = time.time()
    out0 = model.forward(
        input_ids=dummy_input_ids,
        positions=positions0,
        runtime_additional_information=[{}],  # Case 3: silence fallback
    )
    load_elapsed = time.time() - t0
    print(f"    first forward (load+step) in {load_elapsed:.1f}s")
    _assert_omni_output(out0, expect_warmup_or_real=True)
    print(f"    out0.multimodal_outputs['moshi_audio_codes'].shape = "
          f"{tuple(out0.multimodal_outputs['moshi_audio_codes'].shape)}")
    print(f"    out0.multimodal_outputs['is_warmup_frame']        = "
          f"{out0.multimodal_outputs['is_warmup_frame']}")
    print(f"    out0.next_token_id                                 = "
          f"{out0.next_token_id.tolist()}")

    # -- 3. Second forward, feeding silence via runtime_additional_information
    print("\n[4] second forward() — explicit silence via runtime_ai")
    silence_codes = _make_silence_user_codes_frame()
    positions1 = torch.tensor([1], dtype=torch.long)
    t0 = time.time()
    out1 = model.forward(
        input_ids=dummy_input_ids,
        positions=positions1,
        runtime_additional_information=[{
            "user_audio_codes_frame": silence_codes,
        }],
    )
    print(f"    second forward in {time.time() - t0:.2f}s")
    _assert_omni_output(out1, expect_warmup_or_real=True)

    # -- 4. Preprocess + forward with raw waveform (Case 2) ----------------
    print("\n[5] preprocess(raw_wav) → forward() — Case 2 path")
    sample_rate = getattr(
        getattr(vllm_config.model_config.hf_config, "mimi_kwargs", None),
        "sample_rate",
        24000,
    )
    frame_size = int(sample_rate / 12.5)
    wav_frame = _synth_raw_waveform_frame(sample_rate, frame_size)

    t0 = time.time()
    _, _, update = model.preprocess(
        dummy_input_ids, None,
        user_audio_waveform=wav_frame,
    )
    print(f"    preprocess(raw_wav) in {time.time() - t0:.2f}s  "
          f"update_keys={list(update.keys())}")
    assert "user_audio_codes_frame" in update, (
        "preprocess Case 2 path did not populate user_audio_codes_frame; "
        f"got update={update!r}"
    )
    encoded = update["user_audio_codes_frame"]
    print(f"    encoded codes shape = {tuple(encoded.shape)}  "
          f"dtype={encoded.dtype}")
    assert encoded.shape == (1, 8, 1), f"unexpected shape: {encoded.shape}"
    assert encoded.dtype == torch.long

    # Now step one frame with those real codes.
    positions2 = torch.tensor([2], dtype=torch.long)
    t0 = time.time()
    out2 = model.forward(
        input_ids=dummy_input_ids,
        positions=positions2,
        runtime_additional_information=[{
            "user_audio_codes_frame": encoded,
        }],
    )
    print(f"    forward with encoded codes in {time.time() - t0:.2f}s")
    _assert_omni_output(out2, expect_warmup_or_real=True)

    # -- 5. Run the real stage_input_processor ----------------------------
    print("\n[6] unified2mimi stage input processor handoff")
    # unified2mimi expects moshi_audio_codes as [Q, T]. Stage 0's per-frame
    # output is [1, 8]; accumulate two frames to get [8, 2].
    from vllm_omni.model_executor.stage_input_processors.personaplex import (
        unified2mimi,
    )
    frame_a = out1.multimodal_outputs["moshi_audio_codes"][0]  # [8]
    frame_b = out2.multimodal_outputs["moshi_audio_codes"][0]  # [8]
    q_by_t = torch.stack([frame_a, frame_b], dim=-1)           # [8, 2]
    stage_list = [_make_stage0_wrapper(q_by_t)]

    mimi_inputs = unified2mimi(
        stage_list=stage_list,
        engine_input_source=[0],
    )
    assert len(mimi_inputs) == 1
    mimi_prompt = mimi_inputs[0]
    flat = mimi_prompt["prompt_token_ids"]
    print(f"    unified2mimi emitted prompt with {len(flat)} flat tokens "
          f"(expected 8*2=16)")
    assert len(flat) == 16
    ai = mimi_prompt["additional_information"]
    assert ai == {"num_codebooks": 8, "num_frames": 2}
    print(f"    additional_information = {ai}")

    # -- 6. Report frame totals -------------------------------------------
    print("\n[7] forward() stats")
    print(f"    total forwards       : 3")
    print(f"    initial (load)       : {load_elapsed:.1f}s")
    print(f"    warmup frames seen   : "
          f"{sum(1 for o in (out0, out1, out2) if o.multimodal_outputs['is_warmup_frame'])}")

    print("\n" + "=" * 70)
    print("OK — live-forward path is green end-to-end.")
    print("=" * 70)
    return 0


def _assert_omni_output(out, *, expect_warmup_or_real: bool) -> None:
    import torch
    assert out is not None, "forward returned None"
    mm = out.multimodal_outputs
    assert mm is not None and "moshi_audio_codes" in mm, (
        f"forward returned no multimodal_outputs: {out}"
    )
    codes = mm["moshi_audio_codes"]
    assert isinstance(codes, torch.Tensor)
    assert codes.dtype == torch.long, f"codes dtype={codes.dtype}"
    assert codes.shape == (1, 8), f"codes shape={codes.shape}"
    assert "is_warmup_frame" in mm
    assert isinstance(mm["is_warmup_frame"], bool)
    tok = out.next_token_id
    assert isinstance(tok, torch.Tensor)
    assert tok.shape == (1,), f"next_token_id shape={tok.shape}"
    assert tok.dtype == torch.long


if __name__ == "__main__":
    sys.exit(main())
