"""PersonaPlex AsyncOmniEngine boot probe.

This is the last sanity script in the Phase 1 ladder: attempts to
spawn a real ``Omni`` (``AsyncOmniEngine`` under the hood) with
``stage_configs_path=personaplex.yaml`` and drive one request
through ``omni.generate(...)``.

**Expected failure modes.** This is a probe, not a guaranteed-green
test. Likely to hit one of:

1. **vLLM V1 attention backend selection on CPU** — vLLM 0.19's V1
   engine is GPU-first and may fall back to a flash-attn variant
   that explicitly requires CUDA at import time.
2. **Paged KV cache allocation** — the AR scheduler in
   ``OmniARScheduler`` tries to allocate paged KV cache blocks
   sized to ``max_num_batched_tokens=16384``. PersonaPlex's
   LMModel doesn't use paged KV cache at all (it uses NVIDIA's
   ``StreamingContainer`` state internally) but the vLLM wrapper
   still tries to allocate it.
3. **Worker subprocess spawn with ``distributed_executor_backend:
   "mp"``** — spawns a subprocess for each stage; CPU mode still
   triggers the CUDA device probe in worker init.
4. **Custom process function resolution** —
   ``custom_process_next_stage_input_func:
   vllm_omni.model_executor.stage_input_processors.personaplex.unified2mimi``
   must resolve in the subprocess's import path.

Whatever fails first tells us exactly what the remaining Phase 1
gap is. All five PersonaPlex model classes themselves are already
validated by ``sanity_personaplex_live_forward.py``.

Usage on dgxe::

    source ~/vllm-omni-venv/bin/activate
    cd ~/dev/repos/vllm-omni
    CUDA_VISIBLE_DEVICES="" python \\
        design/personaplex/scripts/sanity_personaplex_async_engine.py
"""

from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path


def _find_personaplex_snapshot() -> str:
    hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    root = hf_cache / "hub/models--nvidia--personaplex-7b-v1/snapshots"
    snapshots = sorted(root.iterdir())
    return str(snapshots[-1])


def main() -> int:
    print("=" * 70)
    print("PersonaPlex AsyncOmniEngine boot probe")
    print("=" * 70)

    model_path = _find_personaplex_snapshot()
    # Use the CPU variant if CUDA is hidden; otherwise use the GPU yaml.
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        stage_configs = "vllm_omni/model_executor/stage_configs/personaplex_cpu.yaml"
    else:
        stage_configs = "vllm_omni/model_executor/stage_configs/personaplex.yaml"
    print(f"model_path  : {model_path}")
    print(f"stage yaml  : {stage_configs}")

    # Force PersonaPlexConfig registration with transformers.AutoConfig
    # BEFORE vLLM's ModelConfig construction path runs. The package
    # ``__init__`` performs the registration as an import side effect; we
    # import it explicitly here so that orchestrator thread bring-up sees
    # ``model_type="personaplex"`` as a known architecture.
    t0 = time.time()
    try:
        import vllm_omni.model_executor.models.personaplex  # noqa: F401
        from vllm_omni.entrypoints.omni import Omni

        print(f"[1] Omni + PersonaPlex package imported in {time.time() - t0:.2f}s")
    except Exception as e:
        print(f"[1] FAILED to import Omni or PersonaPlex: {e!r}")
        traceback.print_exc()
        return 1

    # Sanity check: the model_type should now resolve via AutoConfig.
    try:
        from transformers import AutoConfig

        hf_cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=False)
        print(f"    AutoConfig.from_pretrained → {type(hf_cfg).__name__}(model_type={hf_cfg.model_type!r})")
    except Exception as e:
        print(f"    [warn] AutoConfig.from_pretrained still fails: {e!r}")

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
        print(f"\n[2] Omni booted in {time.time() - t0:.1f}s  num_stages={omni.num_stages}")
    except Exception as e:
        print(f"\n[2] Omni boot FAILED after {time.time() - t0:.1f}s")
        print(f"    error: {type(e).__name__}: {e}")
        print()
        traceback.print_exc()
        print()
        print("=" * 70)
        print("Boot failure classification hint:")
        print("-" * 70)
        msg = str(e).lower()
        if "cuda" in msg or "gpu" in msg:
            print(
                "   → CUDA / GPU probe. Even in CPU mode, vLLM V1 engine "
                "tries to initialize\n"
                "     a CUDA platform in worker subprocesses. Likely fix: "
                "force\n"
                "     VLLM_PLATFORM=cpu env var or patch the stage worker."
            )
        elif "attention" in msg or "flash" in msg:
            print(
                "   → Attention backend selection. V1 engine picks a "
                "flash-attn kernel\n"
                "     that can't run on CPU. Likely fix: set\n"
                "     VLLM_ATTENTION_BACKEND=TORCH_SDPA or "
                "TRITON_ATTN_VLLM_V1."
            )
        elif "kv" in msg and "cache" in msg:
            print(
                "   → Paged KV cache allocation. PersonaPlex doesn't use "
                "paged KV;\n"
                "     need to short-circuit the allocator for the unified "
                "stage."
            )
        elif "model_arch" in msg or "registry" in msg:
            print(
                "   → Model registry lookup failed. "
                "PersonaPlexUnifiedForConditionalGeneration\n"
                "     isn't resolving from the stage_type=llm "
                "engine_args.model_arch value."
            )
        elif "import" in msg or "module" in msg:
            print(
                "   → Import resolution inside the stage worker "
                "subprocess. Check\n"
                "     that vllm_omni.model_executor.stage_input_processors."
                "personaplex\n"
                "     resolves in the subprocess PYTHONPATH."
            )
        else:
            print("   → Unclassified. Read the traceback above.")
        print("=" * 70)
        return 2

    print()
    print("[3] Omni is up. Skipping generate() call in this probe — we only wanted to\n    validate boot. Closing.")
    try:
        omni.close()
        print("[4] omni.close() clean")
    except Exception as e:
        print(f"[4] omni.close() FAILED: {e!r}")
        return 3

    print()
    print("=" * 70)
    print("OK — AsyncOmniEngine boot path is green.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
