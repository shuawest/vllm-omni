"""PersonaPlex minimal FastAPI server — Path B.

Exposes PersonaPlex as a tiny HTTP endpoint so you can poke at the model
end-to-end from a browser or ``curl``, without fighting the 30-50 trunk-only
``vllm.entrypoints.*`` / ``vllm.v1.*`` imports that the full vllm-omni
OpenAI API server requires on vLLM 0.9.2.

Architecture
------------
We deliberately skip ``vllm_omni.entrypoints.async_omni.AsyncOmni`` and the
vllm-omni async engine stack entirely — those are written against trunk vLLM
with a heavily refactored subpackage layout and none of it imports on 0.9.2
(dustynv/vllm:0.9.2-r36.4-cu128-24.04). Instead we reuse the exact same raw
moshi primitives that ``sanity_personaplex_live_forward.py`` and
``sanity_personaplex_stage01_chain.py`` exercise:

  * ``_moshi.build_lm_model`` — loads the int4 Helium + Depformer LMModel on
    the compute device, with all the Orin-specific preseed / dequant-scratch
    / meta-coercion / cuBLAS-prime fixes we landed in 79d326e8.
  * ``_moshi.build_lm_gen`` — wraps LMGen streaming state around LMModel.
  * ``_moshi.build_mimi_codec`` — loads the Mimi encoder-decoder pair.
    **Pinned to CPU on cuda deployments** so the ~400 MB of decoder weights
    don't need to fit in the ~0.30 GB of GPU free-pool left after stage 0
    is fully loaded. Mimi decode on CPU is cheap (~tens of ms per frame).
  * ``_moshi.get_silence_user_codes`` — the fixed SILENCE_TOKENS pattern
    LMGen uses when no microphone input is available.

Endpoints
---------
* ``GET /healthz``
      Returns {"status": "ok", "device": ..., "peak_alloc_gb": ..., ...}.
      Useful for smoke-testing and container liveness checks.

* ``GET /``
      Tiny HTML page with a "Generate" button that POSTs to
      ``/v1/audio/generate`` and plays the returned WAV. Zero JS deps.

* ``POST /v1/audio/generate``
      Request body (JSON): {"num_frames": int, ...}
      Response: ``audio/wav`` — the decoded waveform of ``num_frames``
      Moshi-audio code columns produced by LMGen from silence input.

  At 12.5 Hz frame rate (80 ms/frame) + 24 kHz Mimi sample rate, each
  frame decodes to 1920 samples, so ``num_frames=40`` yields ~3.2 s of
  audio. The first ``lm_gen.max_delay`` frames (typically 2) are LMGen
  warmup and contribute no real audio — we skip them transparently.

Concurrency
-----------
One generate at a time, serialized behind an ``asyncio.Lock``. This matches
how the single streaming LMGen state works — the model has exactly one
ring KV cache and one Mimi streaming state, so parallel requests would
corrupt each other.

Usage
-----
On orinw inside the container (via ``run_orin_serve.sh``)::

    python3 /app/vllm-omni/design/personaplex/scripts/serve_personaplex_minimal.py \\
        --host 0.0.0.0 --port 8091

From a Mac / dev laptop::

    # Health check
    curl -s http://orinw:8091/healthz | jq .

    # Generate 40 frames (~3.2 s) of audio and save
    curl -s -X POST http://orinw:8091/v1/audio/generate \\
         -H 'Content-Type: application/json' \\
         -d '{"num_frames": 40}' \\
         -o /tmp/personaplex.wav

    # Or open http://orinw:8091/ in a browser and click Generate.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import io
import os
import sys
import time
import wave
from pathlib import Path
from typing import Any

# --- FastAPI surface --------------------------------------------------------
# Importing fastapi / uvicorn at module load time is fine because both are
# dependencies of vllm itself (they ship in the dustynv container). If this
# ever moves to a slimmer base image, wrap in try/except with a pip hint.
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Imports that cross into torch + the _moshi shim are DEFERRED to startup so
# we can still print --help without dragging in all of PyTorch + CUDA.
# ---------------------------------------------------------------------------


def _load_moshi_shim() -> Any:
    """Load the ``_moshi`` shim by file path.

    We don't require ``vllm_omni`` to be pip-installed — in the Orin
    container it's typically bind-mounted at
    ``/opt/venv/lib/python3.12/site-packages/vllm_omni``. Importing by path
    keeps this script runnable even in weird dev-mount configurations where
    ``vllm_omni`` isn't on ``sys.path`` yet.
    """
    # First try the normal import path (works when vllm_omni is installed
    # or bind-mounted into site-packages).
    try:
        from vllm_omni.model_executor.models.personaplex import _moshi as _m

        return _m
    except Exception:
        pass

    # Fallback: import _moshi/__init__.py by absolute file path.
    repo_root = Path(__file__).resolve().parents[3]  # .../vllm-omni/
    shim_path = repo_root / "vllm_omni/model_executor/models/personaplex/_moshi/__init__.py"
    if not shim_path.exists():
        raise FileNotFoundError(f"Could not find _moshi shim at {shim_path}")
    spec = importlib.util.spec_from_file_location("_personaplex_moshi", shim_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _find_personaplex_checkpoint() -> tuple[str, str]:
    """Return ``(main_weights_path, mimi_weights_path)`` from the HF cache.

    Prefers the int4 checkpoint if it exists next to the bf16 checkpoint —
    that's the only path that fits on the Orin Nano 8 GB budget, and it's
    the path that ``build_lm_model`` auto-detects via safetensors metadata.
    """
    hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    snapshots_root = hf_cache / "hub/models--nvidia--personaplex-7b-v1/snapshots"
    if not snapshots_root.exists():
        raise FileNotFoundError(
            f"PersonaPlex checkpoint not found under {snapshots_root}. "
            f"Download via ``hf download nvidia/personaplex-7b-v1`` first."
        )
    snapshots = sorted(p for p in snapshots_root.iterdir() if p.is_dir())
    if not snapshots:
        raise FileNotFoundError(f"No snapshot directories in {snapshots_root}.")
    # Pick the snapshot that has model.int4.safetensors if present; otherwise
    # fall back to the most recent one.
    chosen = None
    for snap in reversed(snapshots):
        if (snap / "model.int4.safetensors").exists():
            chosen = snap
            break
    if chosen is None:
        chosen = snapshots[-1]

    int4 = chosen / "model.int4.safetensors"
    bf16 = chosen / "model.safetensors"
    if int4.exists():
        main = int4
    elif bf16.exists():
        main = bf16
    else:
        raise FileNotFoundError(
            f"Neither model.int4.safetensors nor model.safetensors in {chosen}"
        )

    mimi_candidates = sorted(chosen.glob("tokenizer-*-checkpoint*.safetensors"))
    if not mimi_candidates:
        raise FileNotFoundError(f"No tokenizer-*-checkpoint*.safetensors in {chosen}")
    return str(main), str(mimi_candidates[0])


# ---------------------------------------------------------------------------
# Server state holder. We keep the heavy model refs here so request handlers
# can access them through ``app.state.pp`` without a module-level global.
# ---------------------------------------------------------------------------
class _PersonaPlexState:
    def __init__(self) -> None:
        self.lm_model: Any = None
        self.lm_gen: Any = None
        self.mimi_codec: Any = None
        self.silence_user_codes: Any = None
        self.device: Any = None
        self.mimi_device: Any = None
        self.sample_rate: int = 24_000
        self.frame_rate: float = 12.5
        self.max_delay: int = 2
        self.lm_kwargs_dim: int = 0
        self.dep_q: int = 0
        self.num_codebooks: int = 0
        self.streaming_active: bool = False
        self.lock = asyncio.Lock()
        self.boot_time_s: float = 0.0
        self.last_generate_s: float = 0.0


def _build_state(*, device: str, dtype_name: str, mimi_on_cpu: bool) -> _PersonaPlexState:
    """Construct the stage-0 LMModel + LMGen + stage-1 Mimi codec."""
    import torch

    _moshi = _load_moshi_shim()

    if dtype_name == "bf16":
        torch_dtype = torch.bfloat16
    elif dtype_name == "fp16":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    state = _PersonaPlexState()
    state.device = torch.device(device)
    # Mimi on CPU when the compute device is cuda: on the Jetson Orin Nano
    # we only have ~0.30 GB of GPU free-pool left after stage 0 is fully
    # loaded, which is not enough for the ~400 MB Mimi decoder. CPU decode
    # is cheap (~tens of ms per frame), so we pay that cost instead.
    # Callers can force Mimi back onto the compute device with
    # ``--no-mimi-cpu`` if they're on dgxe with plenty of VRAM.
    state.mimi_device = torch.device("cpu" if mimi_on_cpu else state.device.type)

    boot_t0 = time.time()

    main_weights, mimi_weights = _find_personaplex_checkpoint()
    print(f"[startup] main weights: {main_weights}", flush=True)
    print(f"[startup] mimi weights: {mimi_weights}", flush=True)
    print(
        f"[startup] stage-0 device: {state.device}  stage-1 mimi device: {state.mimi_device}",
        flush=True,
    )

    # --- Stage 0: LMModel + LMGen (uses all our Orin fixes in build_lm_model)
    t0 = time.time()
    state.lm_model = _moshi.build_lm_model(
        main_weights, device=state.device, dtype=torch_dtype
    )
    state.lm_model.eval()
    state.lm_kwargs_dim = int(getattr(state.lm_model, "dim", 0))
    state.dep_q = int(getattr(state.lm_model, "dep_q", 0))
    state.num_codebooks = int(getattr(state.lm_model, "num_codebooks", 0))
    print(
        f"[startup] LMModel built in {time.time() - t0:.1f}s "
        f"(dim={state.lm_kwargs_dim}, dep_q={state.dep_q}, "
        f"num_codebooks={state.num_codebooks})",
        flush=True,
    )

    state.lm_gen = _moshi.build_lm_gen(state.lm_model, device=state.device)
    state.max_delay = int(getattr(state.lm_gen, "max_delay", 2))
    print(f"[startup] LMGen built (max_delay={state.max_delay})", flush=True)

    # --- Stage 1: Mimi codec on CPU (or compute device if explicitly opted in)
    t0 = time.time()
    state.mimi_codec = _moshi.build_mimi_codec(
        mimi_weights,
        device=state.mimi_device,
        num_codebooks_decode=8,
    )
    state.mimi_codec.eval()
    state.sample_rate = int(state.mimi_codec.sample_rate)
    state.frame_rate = float(state.mimi_codec.frame_rate)
    print(
        f"[startup] Mimi codec built in {time.time() - t0:.1f}s "
        f"(sr={state.sample_rate}, frame_rate={state.frame_rate}, "
        f"num_codebooks={state.mimi_codec.num_codebooks})",
        flush=True,
    )

    # Pre-compute the silence user codes tensor — it's reused every step.
    state.silence_user_codes = _moshi.get_silence_user_codes(state.device, batch_size=1)

    # CRITICAL on Orin Nano: enter LMGen streaming state NOW, during startup,
    # while the preseed pool from ``build_lm_model`` is still the largest it
    # will ever be. ``streaming_forever(1)`` walks the module tree and
    # allocates a ~390 MB ring KV cache split across the 32 Helium layers
    # (each ~12 MB). If we defer this to the first HTTP request, Tegra's
    # ``garbage_collection_threshold:0.6`` has typically released enough of
    # the preseed pool back to the driver by then that the per-layer allocs
    # trip the NVML assert. Doing it here means each layer's ring cache
    # allocation is served from the hot preseed pool. Subsequent request
    # boundaries only need ``reset_streaming()``, which is a zero-alloc
    # state-zeroing op.
    t0 = time.time()
    state.lm_gen.streaming_forever(1)
    state.streaming_active = True
    print(
        f"[startup] LMGen streaming_forever(1) done in {time.time() - t0:.2f}s "
        f"(ring KV cache allocated)",
        flush=True,
    )

    # CRITICAL on Orin Nano, part 2: run a warmup forward RIGHT HERE, during
    # startup, before we return control to uvicorn. The first ``lm_gen.step``
    # after streaming_forever JIT-compiles kernels for every int4 linear /
    # SMHA dequant / depformer matmul in the model and allocates cuBLAS /
    # cuDNN / elementwise-kernel workspaces as a side effect. Those
    # allocations collectively want ~200-300 MB of transient nvmap-backed
    # memory, which is more than the caching-allocator free pool has left
    # once streaming_forever has consumed its share. Doing the warmup here,
    # while the preseed pool is still hot and the driver hasn't yet been
    # asked to reclaim anything, lets the kernel workspaces piggy-back on
    # the preseed reserve. After warmup, PyTorch caches the workspaces as
    # live blocks and all subsequent ``step`` calls reuse them.
    #
    # We step for ``max_delay + 2`` frames: ``max_delay`` warmup frames to
    # flush the depformer delay chain, plus 2 emitting frames to exercise
    # the depformer's per-step cross-attention path in addition to the
    # Helium trunk. The streaming state is reset afterwards so the first
    # real request starts fresh.
    t0 = time.time()
    warmup_frames = max(state.max_delay + 2, 3)
    try:
        import torch as _torch_warmup

        with _torch_warmup.no_grad():
            for _ in range(warmup_frames):
                state.lm_gen.step(input_tokens=state.silence_user_codes)
        if state.device.type == "cuda":
            _torch_warmup.cuda.synchronize(state.device)
        state.lm_gen.reset_streaming()
        print(
            f"[startup] warmup forward: {warmup_frames} frames in "
            f"{time.time() - t0:.2f}s (kernel workspaces allocated, "
            f"streaming state reset)",
            flush=True,
        )
    except Exception as _warmup_err:
        # If warmup fails we want the server to refuse to start cleanly
        # rather than silently proceed to a guaranteed-failing first
        # request. The traceback will show the exact frame / op that OOM'd.
        print(f"[startup] warmup FAILED: {type(_warmup_err).__name__}: {_warmup_err}", flush=True)
        raise

    state.boot_time_s = time.time() - boot_t0
    print(f"[startup] total boot: {state.boot_time_s:.1f}s", flush=True)
    return state


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------
class GenerateRequest(BaseModel):
    num_frames: int = Field(
        default=40,
        ge=1,
        le=500,
        description=(
            "Number of Moshi frames to step LMGen for. Each frame is 80 ms "
            "of audio at 24 kHz (1920 samples). 40 frames ≈ 3.2 s."
        ),
    )
    reset_stream: bool = Field(
        default=True,
        description=(
            "Reset LMGen's streaming state before generating. Set False to "
            "continue generation from the previous request's state (useful "
            "for interactive multi-turn, but requires all calls to hit the "
            "same server instance in order)."
        ),
    )


# ---------------------------------------------------------------------------
# WAV writing helper
# ---------------------------------------------------------------------------
def _encode_wav_pcm16_bytes(waveform_1d: Any, sample_rate: int) -> bytes:
    """Encode a mono float tensor to an in-memory 16-bit PCM WAV blob."""
    import numpy as np
    import torch

    x = waveform_1d.detach().to(device="cpu", dtype=torch.float32).numpy()
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Core frame-stepping routine.
# ---------------------------------------------------------------------------
def _step_and_decode(state: _PersonaPlexState, *, num_frames: int, reset_stream: bool) -> bytes:
    """Run ``num_frames`` LMGen steps, decode via Mimi, return WAV bytes.

    Runs synchronously — the caller is responsible for holding the request
    lock around this. All the per-request work (stepping the transformer,
    stacking codes, Mimi decode) is torch work that would block the event
    loop anyway if we called it directly, so we run the whole function
    inside ``asyncio.to_thread`` from the handler.
    """
    import torch

    # ``streaming_forever`` was called during startup so we can assume
    # streaming state is already entered. Reset per request unless the
    # caller explicitly asked to continue from the previous state.
    assert state.streaming_active, (
        "streaming_forever should have been called during _build_state"
    )
    if reset_stream:
        state.lm_gen.reset_streaming()

    emitted_moshi_frames: list[Any] = []  # list of [1, 8] long tensors
    warmup_seen = 0
    with torch.no_grad():
        for _ in range(num_frames):
            out = state.lm_gen.step(input_tokens=state.silence_user_codes)
            if out is None:
                warmup_seen += 1
                continue
            # LMGen emits [B=1, 1+num_codebooks, 1]:
            #   row 0       = sampled text token
            #   rows 1..1+8 = Moshi-audio codes (8 codebooks)
            #   rows 1+8..  = user-audio echo (we don't use these)
            assert out.ndim == 3 and out.shape[0] == 1, out.shape
            moshi_row = out[0, 1 : 1 + 8, 0]  # [8]
            emitted_moshi_frames.append(moshi_row.unsqueeze(0))  # [1, 8]

    if not emitted_moshi_frames:
        raise RuntimeError(
            f"LMGen emitted 0 frames past warmup ({warmup_seen} warmup frames "
            f"seen; requested {num_frames}). Try increasing num_frames past "
            f"max_delay={state.max_delay}."
        )

    # Stack into [B=1, Q=8, T] long tensor and move to the Mimi device.
    codes_bqt = (
        torch.stack(emitted_moshi_frames, dim=-1)
        .to(device=state.mimi_device, dtype=torch.long)
    )

    # Stage 1: Mimi decode. Fires on CPU if ``mimi_device == "cpu"``.
    with torch.no_grad():
        wav = state.mimi_codec.decode(codes_bqt)
    if isinstance(wav, tuple):
        wav = wav[0]
    # ``wav`` is [B=1, C=1, samples]; collapse the leading dims.
    wav_1d = wav[0, 0]

    return _encode_wav_pcm16_bytes(wav_1d, state.sample_rate)


# ---------------------------------------------------------------------------
# FastAPI app factory
# ---------------------------------------------------------------------------
def build_app(state: _PersonaPlexState) -> FastAPI:
    app = FastAPI(
        title="PersonaPlex Minimal Server",
        description=(
            "Tiny HTTP wrapper around the int4 PersonaPlex-7B model running "
            "on a Jetson Orin Nano Super. Bypasses vllm-omni's AsyncOmni / "
            "OpenAI API layer entirely because that stack requires trunk vLLM "
            "while we're on 0.9.2."
        ),
    )
    app.state.pp = state

    @app.get("/healthz")
    def healthz() -> dict:
        import torch

        info: dict[str, Any] = {
            "status": "ok",
            "stage0_device": str(state.device),
            "stage1_mimi_device": str(state.mimi_device),
            "boot_seconds": round(state.boot_time_s, 2),
            "last_generate_seconds": round(state.last_generate_s, 3),
            "sample_rate": state.sample_rate,
            "frame_rate": state.frame_rate,
            "max_delay": state.max_delay,
            "dim": state.lm_kwargs_dim,
            "dep_q": state.dep_q,
            "num_codebooks": state.num_codebooks,
        }
        if torch.cuda.is_available():
            info["cuda_alloc_gb"] = round(torch.cuda.memory_allocated() / 1e9, 3)
            info["cuda_reserved_gb"] = round(torch.cuda.memory_reserved() / 1e9, 3)
            try:
                free, total = torch.cuda.mem_get_info()
                info["cuda_free_gb"] = round(free / 1e9, 3)
                info["cuda_total_gb"] = round(total / 1e9, 3)
            except Exception:
                pass
        return info

    @app.post("/v1/audio/generate")
    async def generate(req: GenerateRequest) -> Response:
        # Serialize — the LMGen ring cache and Mimi streaming state are not
        # reentrant. One request at a time is fine for "try it out"; real
        # serving would need batching at the scheduler level.
        async with state.lock:
            t0 = time.time()
            try:
                wav_bytes = await asyncio.to_thread(
                    _step_and_decode,
                    state,
                    num_frames=req.num_frames,
                    reset_stream=req.reset_stream,
                )
            except Exception as e:
                # Full traceback to the server log so we can diagnose; short
                # message to the client.
                import traceback

                traceback.print_exc()
                raise HTTPException(status_code=500, detail=f"generate failed: {e}") from e
            state.last_generate_s = time.time() - t0
            print(
                f"[generate] num_frames={req.num_frames}  "
                f"reset={req.reset_stream}  "
                f"elapsed={state.last_generate_s:.2f}s  "
                f"bytes={len(wav_bytes)}",
                flush=True,
            )
            return Response(
                content=wav_bytes,
                media_type="audio/wav",
                headers={
                    "X-PersonaPlex-Frames": str(req.num_frames),
                    "X-PersonaPlex-Elapsed-S": f"{state.last_generate_s:.3f}",
                },
            )

    @app.get("/", response_class=HTMLResponse)
    def root() -> str:
        # Tiny single-page UI: one button, one <audio> tag. No JS deps.
        return _INDEX_HTML

    return app


_INDEX_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>PersonaPlex Minimal</title>
<style>
  body { font-family: -apple-system, sans-serif; max-width: 640px;
         margin: 3em auto; padding: 0 1em; color: #222; }
  h1 { margin-bottom: 0; }
  .sub { color: #888; font-size: 0.9em; margin-top: 0.2em; }
  button { font-size: 1.1em; padding: 0.6em 1.2em; margin-right: 0.5em; }
  label { display: inline-block; margin-right: 0.5em; }
  input[type=number] { width: 5em; font-size: 1em; padding: 0.3em; }
  pre { background: #f4f4f4; padding: 0.8em; border-radius: 4px;
        white-space: pre-wrap; word-break: break-all; }
  audio { width: 100%; margin-top: 1em; }
  .err { color: #c00; }
</style>
</head>
<body>
  <h1>PersonaPlex</h1>
  <div class="sub">int4 · Jetson Orin Nano · /v1/audio/generate</div>

  <p>
    <label>frames:
      <input id="frames" type="number" value="40" min="1" max="500">
    </label>
    <button id="go">Generate</button>
    <span id="status"></span>
  </p>

  <audio id="player" controls></audio>
  <pre id="info"></pre>

<script>
const goBtn = document.getElementById('go');
const framesEl = document.getElementById('frames');
const statusEl = document.getElementById('status');
const player = document.getElementById('player');
const info = document.getElementById('info');

async function refreshInfo() {
  try {
    const r = await fetch('/healthz');
    const j = await r.json();
    info.textContent = JSON.stringify(j, null, 2);
  } catch (e) {
    info.textContent = 'healthz error: ' + e;
  }
}
refreshInfo();

goBtn.addEventListener('click', async () => {
  goBtn.disabled = true;
  statusEl.textContent = ' generating...';
  statusEl.className = '';
  const n = parseInt(framesEl.value, 10) || 40;
  const t0 = performance.now();
  try {
    const r = await fetch('/v1/audio/generate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({num_frames: n, reset_stream: true}),
    });
    if (!r.ok) {
      const err = await r.text();
      throw new Error('HTTP ' + r.status + ': ' + err);
    }
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    player.src = url;
    player.play();
    const dt = ((performance.now() - t0) / 1000).toFixed(2);
    statusEl.textContent = ' done in ' + dt + 's';
    refreshInfo();
  } catch (e) {
    statusEl.textContent = ' ' + e.message;
    statusEl.className = 'err';
  } finally {
    goBtn.disabled = false;
  }
});
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument(
        "--device",
        default=os.environ.get("PERSONAPLEX_DEVICE", "cuda"),
        help="Compute device for stage 0 (LMModel / LMGen). cuda | cpu | cuda:0 ...",
    )
    parser.add_argument(
        "--dtype",
        default="bf16",
        choices=["bf16", "fp16", "fp32"],
        help="Compute dtype for stage 0 non-quantized weights.",
    )
    parser.add_argument(
        "--mimi-cpu",
        dest="mimi_cpu",
        action="store_true",
        default=True,
        help=(
            "(default) Pin Mimi codec to CPU on cuda deployments. Saves "
            "~400 MB of GPU memory at the cost of ~tens of ms per frame."
        ),
    )
    parser.add_argument(
        "--no-mimi-cpu",
        dest="mimi_cpu",
        action="store_false",
        help="Load Mimi on the stage-0 compute device (dgxe-class hardware only).",
    )
    args = parser.parse_args()

    state = _build_state(device=args.device, dtype_name=args.dtype, mimi_on_cpu=args.mimi_cpu)
    app = build_app(state)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
