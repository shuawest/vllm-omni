"""PersonaPlex — NVIDIA ``moshi`` integration shim.

This subpackage is the single integration point between our vLLM-Omni model
code and NVIDIA's PersonaPlex fork of the Kyutai ``moshi`` package. It exists
so that ``personaplex_unified.py`` and ``personaplex_mimi_decoder.py`` can
import ``LMModel`` / ``MimiModel`` / loader factories from **one** stable
location regardless of which deployment phase we are in.

Two-phase vendoring strategy
----------------------------

**Phase 1 — dgxe / dev (current).**
    Re-export from the ``moshi`` package installed editable from
    ``~/personaplex/moshi`` on the DGX Spark build host. This lets us stand
    up stage 0 + stage 1 against the real reference sources without a 30+
    file vendor-and-strip pass up front.

    The consumer code in ``personaplex_unified.py`` /
    ``personaplex_mimi_decoder.py`` imports *only* from this module, never
    directly from ``moshi.*``, so flipping to Phase 2 is a one-file change.

**Phase 2 — Orin Nano deployment (future).**
    Copy a frozen, stripped subset of the NVIDIA ``moshi`` sources under
    this directory (``compression.py``, ``lm.py``, ``loaders.py``, the
    required ``modules/``, ``quantization/``, ``utils/`` files). Strip
    ``CUDAGraphed`` wrappers, retarget ``_lm_kwargs`` at
    ``PersonaPlexConfig``, and rewrite cross-file imports to
    ``from ._utils import ...`` so the subpackage is self-contained and
    does not require the NVIDIA pip package at runtime on the robot.

    See ``design/personaplex/12-dgxe-findings.md`` §"Two-phase vendoring"
    for the full rationale and ``NOTICE.txt`` for provenance + allowed
    modifications.

Why the indirection?
--------------------

PersonaPlex ships a minimal ``config.json`` (``{"model_type":
"personaplex", "version": "7b-v1"}``) and Kyutai-native safetensors key
names, so the checkpoint is not loadable via HuggingFace
``transformers.MoshiForConditionalGeneration``. NVIDIA's fork knows how to
load it; we either depend on that fork (Phase 1) or ship a vendored copy
(Phase 2).

Public surface
--------------

Consumers should import only the names listed in ``__all__``:

    from ._moshi import LMModel, LMGen, MimiModel, build_mimi_codec, build_lm_model

The ``build_*`` helpers centralize the "load weights, apply the two
PersonaPlex-specific patches, move to device" recipe so
``personaplex_unified.py`` / ``personaplex_mimi_decoder.py`` stay thin.

Imports are lazy — ``import vllm_omni.model_executor.models.personaplex``
does NOT pull in the ``moshi`` package, so CI tests that only exercise
config dataclasses + prefix routing + stage input processors can run on a
machine that has no ``moshi`` installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

# -- Lazy re-exports ---------------------------------------------------------
#
# We deliberately do NOT do ``from moshi.models.lm import LMModel`` at module
# load: that would make every PersonaPlex import hard-depend on the ``moshi``
# package being installed, which breaks the CPU skeleton tests. Instead each
# public name is resolved on first attribute access.

if TYPE_CHECKING:  # pragma: no cover -- type stubs only
    from moshi.models.compression import MimiModel
    from moshi.models.lm import LMGen, LMModel


_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "LMModel": ("moshi.models.lm", "LMModel"),
    "LMGen": ("moshi.models.lm", "LMGen"),
    "MimiModel": ("moshi.models.compression", "MimiModel"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_ATTRS:
        mod_name, cls_name = _LAZY_ATTRS[name]
        import importlib

        try:
            mod = importlib.import_module(mod_name)
        except ImportError as e:
            raise ImportError(
                f"PersonaPlex: cannot import {name!r} from {mod_name!r}. "
                f"Phase 1 requires NVIDIA's PersonaPlex fork of the ``moshi`` "
                f"package to be installed (see "
                f"design/personaplex/12-dgxe-findings.md). On dgxe: "
                f"``pip install -e ~/personaplex/moshi`` inside the vllm-omni "
                f"venv. Phase 2 will ship a vendored copy under this directory."
            ) from e
        return getattr(mod, cls_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# -- Factory helpers ---------------------------------------------------------


def build_mimi_codec(
    weights_path: str,
    *,
    device: Any,
    num_codebooks_decode: int = 8,
) -> Any:
    """Construct a PersonaPlex-compatible Mimi codec and load its weights.

    Wraps NVIDIA's ``moshi.models.loaders.get_mimi`` so the call site in
    ``personaplex_mimi_decoder.py`` does not hardcode the factory import.

    Args:
        weights_path: Absolute path to the ``tokenizer-*.safetensors`` file
            that ships alongside ``model.safetensors`` in the PersonaPlex
            checkpoint directory.
        device: Torch device to place the codec on (the NVIDIA factory
            accepts ``torch.device`` or string).
        num_codebooks_decode: Number of codebooks the decoder should actually
            use at inference time. PersonaPlex trains with 32 and decodes
            with 8 (the Moshi-audio half of the dual-stream buffer).

    Returns:
        A ready-to-call ``MimiModel`` instance with weights loaded and
        ``set_num_codebooks(num_codebooks_decode)`` already applied.
    """
    try:
        from moshi.models.loaders import get_mimi
    except ImportError as e:
        raise ImportError(
            "PersonaPlex: cannot import ``moshi.models.loaders.get_mimi``. "
            "Phase 1 requires the NVIDIA PersonaPlex fork of the moshi "
            "package. See design/personaplex/12-dgxe-findings.md."
        ) from e

    codec = get_mimi(weights_path, device=device)
    # Defensive: ``get_mimi`` already calls set_num_codebooks(8), but make
    # the contract explicit at the call site in case PersonaPlex ever flips
    # the default.
    codec.set_num_codebooks(num_codebooks_decode)
    return codec


def build_lm_gen(
    lm_model: Any,
    *,
    device: Any,
    sample_rate: int = 24_000,
    frame_rate: float = 12.5,
    use_sampling: bool = True,
    temp: float = 0.8,
    temp_text: float = 0.7,
    top_k: int = 250,
    top_k_text: int = 25,
    **extra: Any,
) -> Any:
    """Construct NVIDIA's ``LMGen`` wrapper around a loaded ``LMModel``.

    ``LMGen`` owns the per-frame streaming-state buffer (a circular cache
    of shape ``[B, num_codebooks, max_delay + 3]``) that keeps the delayed
    text + audio codebook sequence consistent across ``step()`` calls. It
    also holds the custom sampling logic (temperature + top-k per stream)
    and the inner depformer loop that emits the full audio column per
    frame — replicating this from scratch would mean re-implementing
    ~200 lines of subtle delay/position arithmetic, so we reuse it.

    Args:
        lm_model: A ``moshi.models.lm.LMModel`` instance, typically from
            :func:`build_lm_model`. Must be in ``eval()`` mode.
        device: Torch device for the internal streaming buffers. Should
            match ``lm_model.device``.
        sample_rate / frame_rate: Used by LMGen to compute the internal
            ``frame_size`` for voice-prompt handling; default to
            PersonaPlex's 24 kHz / 12.5 Hz layout.
        use_sampling / temp / temp_text / top_k / top_k_text: Sampling
            hyperparameters for the text and audio streams, matching
            NVIDIA's ``offline.py`` defaults.
        **extra: Forwarded as-is to ``LMGen.__init__`` for advanced
            knobs (``audio_silence_frame_cnt``, ``report_loss``, etc.).

    Returns:
        A ready-to-use ``LMGen`` instance. Callers are responsible for
        entering streaming mode (``lm_gen.streaming_forever(batch_size)``
        or ``with lm_gen.streaming(batch_size): ...``) before calling
        ``step()``.
    """
    try:
        from moshi.models.lm import LMGen
    except ImportError as e:
        raise ImportError(
            "PersonaPlex: cannot import ``moshi.models.lm.LMGen``. "
            "Phase 1 requires the NVIDIA PersonaPlex fork of the moshi "
            "package. See design/personaplex/12-dgxe-findings.md."
        ) from e

    assert not lm_model.training, (
        "PersonaPlex build_lm_gen requires lm_model to be in eval() mode; call lm_model.eval() before passing it in."
    )
    return LMGen(
        lm_model,
        device=device,
        sample_rate=sample_rate,
        frame_rate=frame_rate,
        use_sampling=use_sampling,
        temp=temp,
        temp_text=temp_text,
        top_k=top_k,
        top_k_text=top_k_text,
        **extra,
    )


def get_silence_user_codes(device: Any, batch_size: int = 1) -> Any:
    """Return a one-frame silence user-audio code tensor.

    PersonaPlex's unified AR stage always needs a user-audio input column
    per frame (the model is dual-stream). In TTS-only mode we have no
    actual user microphone, so we feed NVIDIA's hardcoded ``SILENCE_TOKENS``
    pattern — the same constant LMGen itself uses for its
    ``_encode_zero_frame`` helper. Shape matches ``prepare_step_input``
    expectations: ``[B, AUDIO_TOKENS_PER_STREAM=8, 1]``.

    Args:
        device: Target torch device.
        batch_size: Batch dimension; Phase 1 only exercises ``B=1``.

    Returns:
        ``torch.LongTensor`` of shape ``[batch_size, 8, 1]``.
    """
    try:
        import torch
        from moshi.models.lm import SILENCE_TOKENS
    except ImportError as e:
        raise ImportError(
            "PersonaPlex: cannot import SILENCE_TOKENS from "
            "``moshi.models.lm``. Phase 1 requires the NVIDIA PersonaPlex "
            "fork. See design/personaplex/12-dgxe-findings.md."
        ) from e

    codes = torch.as_tensor(SILENCE_TOKENS, dtype=torch.long, device=device)
    return codes.view(1, -1, 1).expand(batch_size, -1, 1).contiguous()


def build_lm_model(
    weights_path: str,
    *,
    device: Any,
    dtype: Any = None,
    copy_missing_weights: bool = True,
    extra_preseed_bytes: int = 0,
) -> Any:
    """Construct a PersonaPlex ``LMModel`` and load its weights.

    Dispatches between two loading paths:

    1. **bf16 path** (default). Delegates to NVIDIA's
       ``moshi.models.loaders.get_moshi_lm``, which constructs the model
       on ``meta``, loads the full bf16 state_dict, applies the two
       historical patches (depformer ``self_attn`` shape expand + copy
       ``gating/linears/depformer_in/depformer_emb`` keys ``0..7 →
       8..15``), then ``assign=True`` s the tensors onto the model. For
       the PersonaPlex checkpoint both patches are effectively no-ops
       (``dep_q=16`` and all 16 gating groups ship pre-expanded), but we
       keep using ``get_moshi_lm`` so that any future Moshi-format
       checkpoints keep working through the same entry point.

    2. **int4 path**. Triggered when ``weights_path`` points at a file
       produced by ``design/personaplex/scripts/quantize_personaplex_int4.py``
       (detected via safetensors metadata ``quant.format ==
       int4_g128_sym_v1``). This path:

         a. Constructs the ``LMModel`` skeleton on ``device="meta"`` so
            no weight memory is allocated.
         b. Walks the skeleton and replaces every matching ``nn.Linear``
            with an uninitialized :class:`Int4Linear` — packed uint8 +
            fp16 scale buffers allocated on the real ``device``. The
            meta-resident Linear weight never materializes.
         c. Calls ``model.to_empty(device=device)`` to materialize the
            remaining non-Int4 tensors (embeddings, norms, output
            heads) as empty bf16 buffers on the real device.
         d. Stream-loads the int4 checkpoint key-by-key into the packed
            buffers (quantized rows) and state_dict slots (kept-bf16
            rows) via :func:`stream_load_int4_state_dict`.

       Peak GPU memory during step (d) never exceeds the int4
       footprint (~5 GB for PersonaPlex-7B), which is what makes the
       Orin Nano deployment possible.

    Args:
        weights_path: Absolute path to either ``model.safetensors``
            (bf16 path) or ``model.int4.safetensors`` (int4 path).
        device: Torch device for the model.
        dtype: Compute dtype for activations and non-quantized weights;
            defaults to ``torch.bfloat16`` to match NVIDIA's reference.
            The int4 path dequantizes inside ``forward`` back to this
            dtype before the matmul.
        copy_missing_weights: Forwarded to ``get_moshi_lm`` on the bf16
            path. Ignored on the int4 path because the checkpoint is
            already fully expanded.

    Returns:
        A ready-to-call ``LMModel`` instance in ``eval()`` mode. On the
        int4 path the module tree contains :class:`Int4Linear` modules
        at every matching position.
    """
    try:
        import torch
        from moshi.models.lm import LMModel
        from moshi.models.loaders import _lm_kwargs as _moshi_lm_kwargs
        from moshi.models.loaders import get_moshi_lm
    except ImportError as e:
        raise ImportError(
            "PersonaPlex: cannot import ``moshi.models.loaders.get_moshi_lm``. "
            "Phase 1 requires the NVIDIA PersonaPlex fork of the moshi "
            "package. See design/personaplex/12-dgxe-findings.md."
        ) from e

    if dtype is None:
        dtype = torch.bfloat16

    # Late import to keep CPU-only unit tests importable even if torch.nn
    # machinery isn't fully available.
    from .._quant_int4 import (
        GROUP_SIZE as _INT4_GROUP_SIZE,
        Int4Arena,
        attach_int4_dequant_scratch,
        is_int4_checkpoint,
        plan_int4_arena,
        plan_int4_arena_smha,
        plan_int4_dequant_scratch_bytes,
        plan_kept_bf16_arena,
        plan_ring_kv_cache_bytes,
        pre_materialize_kept_bf16,
        stream_load_int4_state_dict,
        swap_linears_to_int4,
        swap_smha_to_int4,
    )

    if weights_path is not None and is_int4_checkpoint(weights_path):
        # ---- int4 path ---------------------------------------------------
        # Construct the LMModel skeleton on meta so no weight memory is
        # allocated. We replicate the kwarg setup that get_moshi_lm uses
        # internally (dep_q=16, copy of _lm_kwargs).
        lm_kwargs = dict(_moshi_lm_kwargs)
        lm_kwargs["dep_q"] = 16

        # -- Helium KV-cache context override (Jetson Orin Nano fit) --------
        #
        # Moshi's default ``_lm_kwargs["context"] = 3000`` sets the Helium
        # transformer's attention / ring-KV-cache capacity to 3000 tokens
        # (≈4 min of history at 12.5 Hz). On a discrete-GPU host this is
        # free; on the Orin Nano 8 GB budget it's not:
        #
        #   32 layers × 2 (K+V) × 32 heads × 128 dim × 3000 × 2 bytes
        #     = 1.57 GB of KV cache allocated inside ``streaming_forever``.
        #
        # Combined with the 4.74 GB int4 model footprint, total CUDA
        # reservation needed is ~6.31 GB — but post-VllmConfig the Orin
        # only has ~5.10 GB of CUDA-accessible free memory, so the KV
        # cache alloc trips Tegra's NVML assert immediately after model
        # load completes.
        #
        # The ring-cache is rotational: effective history is capped at
        # ``context`` tokens regardless of how long the conversation has
        # been running. Reducing from 3000 → 750 drops KV cache footprint
        # to ~0.39 GB (saves ~1.18 GB) and still gives 60 s of history at
        # 12.5 Hz, which is plenty for turn-based TTS. Total reservation
        # then fits in the budget with ~0.5 GB headroom for activations.
        #
        # CUDA-only: on CPU / dgxe / discrete-GPU paths we leave the
        # moshi default untouched so correctness baselines don't drift.
        _dev_t_for_ctx = getattr(torch.device(device), "type", str(device))
        if _dev_t_for_ctx == "cuda":
            lm_kwargs["context"] = 750

        model = LMModel(device="meta", dtype=dtype, **lm_kwargs)

        # -- Force every param/buffer to meta ----------------------------
        #
        # ``LMModel(device="meta", ...)`` mostly does the right thing,
        # but a handful of submodules (notably ``text_linear`` and
        # ``out_norm``, plus a couple of inner moshi norms) are
        # constructed via plain ``nn.Linear(...)`` / ``create_norm_fn``
        # WITHOUT forwarding the ``device`` kwarg. Those land on CPU
        # at construction time, so the kept-bf16 planner / materializer
        # below — which filters by ``p.device.type == "meta"`` —
        # silently skips them. The model then enters the first forward
        # with ``text_linear.weight`` still on CPU, and the second
        # forward (the first one that actually exercises the text head;
        # the warmup frame skips it) trips ``F.linear`` with
        # ``mat2 device cpu vs mat1 device cuda``.
        #
        # Walk the entire tree once and force every non-meta param /
        # buffer to a meta-resident copy of the same shape and dtype.
        # The subsequent kept-arena planning then sees them, the
        # materializer carves them out of the arena on the right device,
        # and the stream loader fills them from the int4 checkpoint's
        # kept-bf16 namespace.
        #
        # Safe because moshi's ``__init__`` only random-initializes
        # these tensors — the checkpoint immediately overwrites them
        # in the loader pass, so we lose nothing by dropping the
        # in-memory CPU copies.
        # IMPORTANT dtype coercion: cast floating-point tensors to the
        # caller-requested ``dtype`` right here at meta-creation time.
        # Without this, moshi's default-fp32 tensors (``text_linear``,
        # ``out_norm``, ...) come back as fp32 after the residual
        # materialize pass, and the later ``model.to(dtype=bf16)`` at
        # the bottom of this function has to allocate a 2x peak
        # temporary to do the real fp32→bf16 cast. On fragmented
        # preseed pools (25+ retries during int4 swap) no single free
        # block is large enough for the ~260 MB ``text_linear.weight``
        # cast temp, and the call OOMs even though total free ≈ 480 MB.
        # By casting at meta, ``model.to(dtype)`` becomes a no-op on
        # these tensors — they land on cuda already at the target dtype.
        for _coerce_mod in model.modules():
            for _pname, _p in list(_coerce_mod._parameters.items()):
                if _p is None or _p.device.type == "meta":
                    continue
                _target_dtype = (
                    dtype
                    if (dtype is not None and _p.dtype.is_floating_point)
                    else _p.dtype
                )
                _coerce_mod._parameters[_pname] = torch.nn.Parameter(
                    torch.empty(_p.shape, dtype=_target_dtype, device="meta"),
                    requires_grad=_p.requires_grad,
                )
            for _bname, _b in list(_coerce_mod._buffers.items()):
                if _b is None or _b.device.type == "meta":
                    continue
                _target_dtype = (
                    dtype
                    if (dtype is not None and _b.dtype.is_floating_point)
                    else _b.dtype
                )
                _coerce_mod._buffers[_bname] = torch.empty(
                    _b.shape, dtype=_target_dtype, device="meta"
                )

        # -- Kept-bf16 arena FIRST --------------------------------------
        #
        # On the Jetson Orin Nano we have to pre-allocate the ~830 MB
        # of non-quantized float tensors (text embedding, depformer
        # embeddings, all output heads, norms, rotary caches, ...) as
        # a single contiguous arena BEFORE the int4 swap runs. If we
        # leave them to per-module ``torch.empty`` at the end, the
        # ~1,100 int4 swap allocs upstream fragment the nvmap sysmem
        # pool enough that the ~260 MB ``emb.weight`` allocation
        # trips ENOMEM with ~1.4 GB nominally free.
        #
        # Doing it up front, when ``cuda_free ≈ 4.2 GB`` and the
        # caching allocator is empty, is the path that reliably lands
        # on Tegra's forked PyTorch. See :class:`KeptBf16Arena`'s
        # docstring for the measured numbers.
        #
        # We still log the planned int4 footprint purely for
        # diagnostic symmetry with the kept-arena log line; no
        # ``Int4Arena`` is constructed — the int4 swap falls back to
        # its per-module torch.empty path, which is the allocation
        # pattern the baseline verified works on this hardware.
        _dev_type = getattr(torch.device(device), "type", str(device))
        _is_cuda = _dev_type == "cuda"

        def _log_mem(tag: str) -> None:
            if not _is_cuda:
                return
            try:
                _free, _total = torch.cuda.mem_get_info()
                _alloc = torch.cuda.memory_allocated()
                _resv = torch.cuda.memory_reserved()
                print(
                    f"    [{tag}] cuda_free={_free / 1e9:.2f}GB  "
                    f"alloc={_alloc / 1e9:.2f}GB  "
                    f"reserved={_resv / 1e9:.2f}GB",
                    flush=True,
                )
            except Exception as _e:
                print(f"    [{tag}] mem_get_info failed: {_e}", flush=True)

        _log_mem("build-lm-start")

        try:
            _packed_bytes, _scale_elems = plan_int4_arena(
                model, group_size=_INT4_GROUP_SIZE
            )
            _kept_bytes = plan_kept_bf16_arena(model, dtype=dtype)
            # Estimate the RingKVCache footprint every SMHA will allocate
            # at ``streaming_forever`` time. On the Jetson Orin Nano we
            # must include this in the preseed total so the caching
            # allocator still has large free blocks left to serve
            # ``_init_streaming_state`` after the int4 swap completes —
            # without this, the first per-layer ``torch.zeros`` call
            # trips Tegra's NVML assert even though the int4 model
            # loaded successfully.
            _kv_bytes = plan_ring_kv_cache_bytes(model, batch_size=1, dtype=dtype)
            # Size the shared Int4DequantScratch from the meta tree too.
            # This runs before the swap passes, so we see the original
            # nn.Linear / StreamingMultiheadAttention shapes — the
            # planner returns the same byte count that
            # ``attach_int4_dequant_scratch`` will ultimately allocate.
            _scratch_bytes = plan_int4_dequant_scratch_bytes(
                model, group_size=_INT4_GROUP_SIZE, dequant_dtype=dtype
            )
            print(
                f"    [plan] int4_packed={_packed_bytes / 1e9:.2f}GB  "
                f"int4_scale={_scale_elems * 2 / 1e9:.3f}GB  "
                f"kept_float={_kept_bytes / 1e9:.2f}GB  "
                f"ring_kv={_kv_bytes / 1e9:.2f}GB  "
                f"dequant_scratch={_scratch_bytes / 1e9:.3f}GB  "
                f"extra={extra_preseed_bytes / 1e9:.3f}GB",
                flush=True,
            )
        except Exception as _e:
            print(f"    [plan] FAILED: {type(_e).__name__}: {_e}", flush=True)
            raise

        # -- Preseed the caching allocator ------------------------------
        #
        # Tegra's forked PyTorch caps the effective per-process CUDA
        # reservation at ~3.75 GB when allocations are driven by the
        # standard per-module growth path: the allocator creates a
        # new segment for each large ``torch.empty`` call and at some
        # point ``cudaMalloc`` returns OOM even though NVML reports
        # ``cuda_free`` well above zero. The subsequent NVML query
        # path in the allocator's OOM handler then trips an
        # ``NVML_SUCCESS == r INTERNAL ASSERT``.
        #
        # Workaround: issue a pair of large ``torch.empty`` calls up
        # front, sized so their sum covers the full int4 + kept-bf16
        # budget, and immediately ``del`` each one. The caching
        # allocator keeps the freed blocks as ``large_blocks`` free
        # segments. Every subsequent allocation is then served from
        # that pool (the allocator splits these big free blocks to
        # serve smaller requests), so no fresh ``cudaMalloc`` is ever
        # issued during the swap passes — and the NVML-query path is
        # never reached.
        #
        # Why TWO preseeds instead of one? On this hardware a single
        # ``torch.empty`` larger than ~3 GB intermittently trips the
        # same NVML assert at allocation time (Tegra's "progressive
        # single alloc ceiling" measured earlier). Two ~2.5 GB calls
        # comfortably stay under that ceiling while still leaving the
        # allocator with ~5 GB of cached free memory to serve the
        # swap.
        #
        # Budget math on PersonaPlex:
        #   kept_float  ~ 0.66 GB
        #   int4_packed ~ 3.94 GB
        #   int4_scale  ~ 0.12 GB
        #   -------------------------
        #   total       ~ 4.72 GB
        #
        # Preseed sizing adds a modest slack to absorb allocator
        # metadata + block rounding.
        if _is_cuda:
            torch.cuda.empty_cache()
            # Preseed covers ONLY the swap-time allocations: int4
            # packed + int4 scale + kept-bf16. The RingKVCache allocs
            # that ``_init_streaming_state`` issues later run through
            # the same caching allocator, and the ~0.33 GB free pool
            # that survives swap completion is enough to serve the
            # per-layer ~8 MB ``torch.zeros`` calls without triggering
            # a fresh cudaMalloc — the allocator splits leftover
            # fragments from the preseed pool instead.
            #
            # Earlier attempts that folded ``_kv_bytes`` into
            # ``_preseed_total`` pushed the total past ~5.1 GB, which
            # is the measured cuda_free on this hardware after
            # VllmConfig runs, so the third preseed chunk tripped the
            # NVML assert for want of actual physical memory. We
            # instead shrink the KV cache via ``context`` override
            # above (3000 → 750 for Helium) so the ~0.33 GB free pool
            # after swap completion is enough to serve it.
            # Include EVERY long-lived allocation the build + streaming
            # path will make: int4 packed + int4 scale + kept-bf16 +
            # the shared Int4DequantScratch + the per-layer RingKVCache
            # that ``streaming_forever`` allocates at LMGen init.
            #
            # We previously excluded ``_kv_bytes`` and ``_scratch_bytes``
            # from the preseed and relied on the ~0.33 GB free pool
            # that survives swap completion to serve them. That worked
            # when nvmap was clean (the caching allocator grew the
            # pool via fresh cudaMalloc), but on fragmented nvmap
            # those growth requests trip the NVML assert. Folding
            # both into the preseed means every allocation is served
            # from the pre-claimed pool with no new cudaMalloc at
            # runtime — the only path that reliably avoids the NVML
            # trip across nvmap fragmentation states.
            _preseed_total = (
                int(_packed_bytes)
                + int(_scale_elems) * 2
                + int(_kept_bytes)
                + int(_scratch_bytes)
                + int(_kv_bytes)
                # Caller-requested additional preseed bytes. On the Orin
                # Nano the caller (personaplex_unified) uses this to
                # reserve pool space for the user-side Mimi encoder,
                # which is built eagerly right after ``build_lm_model``
                # returns. Without this extra budget, the encoder build
                # would issue a fresh cudaMalloc on a ~0.4 GB free pool
                # and trip Tegra's NVML assert.
                + int(extra_preseed_bytes)
            )
            # NO slack — the Orin Nano budget is so tight that adding
            # even 200 MB of slack to the preseed pushes us from 2
            # chunks to 3 on this hardware, and 3 chunks consistently
            # trips the NVML assert on the third allocation (nvmap
            # page-pool fragmentation accumulates per chunk). The
            # caching allocator will split the preseed blocks as
            # needed to serve the ~600 smaller swap allocations that
            # follow, so we don't need explicit headroom in the
            # preseed — the 200 MB "tail" that the allocator retains
            # after the swap is already enough slack for bias /
            # norm / KV-cache allocations.
            # Cap each preseed chunk at ~2.5 GB. The earliest
            # successful run on this hardware split 4.93 GB into two
            # 2.47 GB chunks and that pattern remains the most
            # reliable — we want exactly 2 chunks regardless of
            # total size. 3 chunks have repeatedly tripped the NVML
            # assert on the third chunk because of accumulated
            # page-pool fragmentation.
            _preseed_chunk_cap = int(2.5 * 1024 * 1024 * 1024)
            _n_chunks = max(
                2, (_preseed_total + _preseed_chunk_cap - 1) // _preseed_chunk_cap
            )
            _chunk_bytes = (_preseed_total + _n_chunks - 1) // _n_chunks
            print(
                f"    [preseed] total={_preseed_total / 1e9:.2f}GB  "
                f"n_chunks={_n_chunks}  chunk={_chunk_bytes / 1e9:.2f}GB",
                flush=True,
            )
            # Retry-with-halving preseed driver.
            #
            # Tegra's nvmap page pool fragments unpredictably between
            # runs: a 2.47 GB chunk might succeed as the second of a
            # 2-chunk plan in run A, but a 2.36 GB chunk fails as the
            # second of a 2-chunk plan in run B with the same pre-load
            # free memory. Once a large cudaMalloc fails on Tegra the
            # NVML assert path fires and the subsequent behavior is
            # undefined, so we cannot just retry the same size — we
            # have to halve the request and accept that we'll need
            # more small segments to reach the same total.
            #
            # The allocator still retains all *successful* preseed
            # blocks in its free pool regardless of how many segments
            # they were split across, so downstream swap allocations
            # are still served out of the preseed pool. Fragmentation
            # inside the pool is fine because the kept-bf16 arena,
            # SMHA arena, and per-module Int4Linear allocs all fit in
            # 512 MiB slabs or smaller.
            # CRITICAL: accumulate the chunk refs in a list and only
            # drop them at the END. Dropping per-iteration causes the
            # caching allocator to reuse the same freed block for the
            # next ``torch.empty`` call — we'd "successfully preseed"
            # N chunks and still end up with only 1 chunk's worth of
            # reserved memory in the free pool.
            _seeds: list[torch.Tensor] = []
            _remaining = _preseed_total
            # Floor at 8 MiB so we can still make forward progress even
            # when nvmap is heavily fragmented. The Tegra cudaMalloc path
            # succeeds more reliably at small sizes (8-16 MiB), so
            # allowing the halver to walk all the way down squeezes out
            # the last few hundred MB of reservable memory that the old
            # 256 MiB floor left on the table.
            _min_chunk = 8 * 1024 * 1024
            _try_bytes = _chunk_bytes
            _chunk_i = 0
            # Count consecutive failures at the current size so we halve
            # rather than spin forever on a broken alloc path.
            _fail_streak = 0
            _fail_streak_limit = 2
            while _remaining > 0:
                _take = min(_try_bytes, _remaining)
                try:
                    _seeds.append(
                        torch.empty(_take, dtype=torch.uint8, device=device)
                    )
                except Exception as _e:
                    _fail_streak += 1
                    # Give the same size another shot before halving —
                    # Tegra nvmap allocations are intermittently flaky,
                    # and a retry is essentially free if it succeeds.
                    if _fail_streak < _fail_streak_limit:
                        print(
                            f"    [preseed] chunk {_chunk_i} size={_take / 1e9:.2f}GB FAILED, "
                            f"retry {_fail_streak}/{_fail_streak_limit} at same size",
                            flush=True,
                        )
                        continue
                    if _try_bytes <= _min_chunk:
                        print(
                            f"    [preseed] FAILED at chunk {_chunk_i} "
                            f"size={_take / 1e9:.2f}GB (min reached): "
                            f"{type(_e).__name__}: {str(_e)[:160]}",
                            flush=True,
                        )
                        break
                    _try_bytes = max(_min_chunk, _try_bytes // 2)
                    _fail_streak = 0
                    print(
                        f"    [preseed] chunk {_chunk_i} size={_take / 1e9:.2f}GB FAILED, "
                        f"halving to chunk={_try_bytes / 1e9:.2f}GB",
                        flush=True,
                    )
                    continue
                _remaining -= _take
                _fail_streak = 0
                _log_mem(f"post-preseed-alloc-{_chunk_i}")
                _chunk_i += 1
            # Now drop every reference at once so every successfully
            # seeded block returns to the caching allocator's free
            # pool. We do NOT call ``torch.cuda.empty_cache()`` —
            # that would hand the blocks back to the driver and
            # defeat the whole preseed.
            _seeds.clear()
            del _seeds
            _log_mem("post-preseed-free")

        _log_mem("pre-kept-alloc")

        _kept_arena = pre_materialize_kept_bf16(
            model,
            device=device,
            dtype=dtype,
        )
        _log_mem("post-kept-alloc")
        print(
            f"    [kept-arena-stats] used="
            f"{_kept_arena.stats()['float_used_bytes'] / 1e9:.2f}GB",
            flush=True,
        )

        # -- SMHA-only int4 arena (BEFORE the Linear swap) ---------------
        #
        # Tegra's forked CUDACachingAllocator trips an intermittent
        # ``NVML_SUCCESS == r INTERNAL ASSERT`` when you ask it for a
        # single large ``torch.empty`` allocation AFTER cumulative
        # reservations have climbed past ~3-4 GB. Measured: a clean
        # 0.96 GB alloc at ``cuda_free=1.60 GB`` (post-swap_linears)
        # trips immediately; the same 0.96 GB alloc at
        # ``cuda_free=4.45 GB`` (post-kept-bf16, pre-swap_linears)
        # succeeds without any NvMap retries.
        #
        # So we allocate BOTH large contiguous arenas up front — kept
        # above, SMHA here — then let the Linear swap use per-module
        # allocs in what's left. The Linear swap has ~600 small allocs
        # that the caching allocator's expandable segment can absorb
        # into one or two existing blocks without ever needing a
        # growth step past the current ceiling.
        #
        # Order is important: if we did kept→Linear→SMHA, the 0.96 GB
        # SMHA alloc at the end hits the NVML trip. If we do
        # kept→SMHA→Linear, every big alloc happens while cuda_free
        # is still > 3 GB, staying well inside the single-allocation
        # ceiling measured on this hardware.
        _smha_packed, _smha_scale = plan_int4_arena_smha(
            model, group_size=_INT4_GROUP_SIZE
        )
        print(
            f"    [smha-plan] packed={_smha_packed / 1e9:.2f}GB  "
            f"scale={_smha_scale * 2 / 1e9:.3f}GB",
            flush=True,
        )
        # NOTE: do NOT call ``torch.cuda.empty_cache()`` here. An
        # earlier iteration did, with the intent of "making room" for
        # the ~0.96 GB SMHA arena allocation. In practice, on Tegra
        # that's actively harmful: the preseed pool has already
        # claimed ~4.7 GB of reserved-but-free nvmap pages, and
        # ``empty_cache`` hands those back to the driver. When
        # nvmap is already fragmented, re-acquiring those pages via
        # fresh ``cudaMalloc`` calls from ``Int4Arena``'s constructor
        # and the subsequent ``swap_linears_to_int4`` per-module
        # allocations trips the NVML assert. Leaving the preseed
        # pool intact lets both the SMHA arena and the Linear swap
        # come straight out of the caching allocator's free blocks
        # with no new ``cudaMalloc`` calls — measured failure-free.
        _log_mem("pre-smha-arena")
        _smha_arena = Int4Arena(
            device=device,
            packed_bytes=_smha_packed,
            scale_elems=_smha_scale,
            scale_dtype=dtype,
            # Single-slab regime for SMHA: total packed is ~0.96 GB,
            # well under the 2-3 GB single-torch.empty ceiling when
            # cuda_free is still > 4 GB at this point in the build.
            # SMHA packed buffers are all ~24 MB and we allocate
            # exactly ``_smha_packed`` bytes of slab, so none of them
            # can straddle the single slab boundary — pass
            # ``extra_slabs=0`` to skip the default safety padding
            # slab. Without this, the arena reserves 2 × 0.96 GB and
            # leaves swap_linears without enough budget for its
            # ~2.9 GB of per-module allocations.
            slab_bytes=max(1, _smha_packed),
            extra_slabs=0,
        )
        _log_mem("post-smha-arena")

        # Class-promote every moshi StreamingMultiheadAttention so its
        # ``in_proj_weight`` Parameter is replaced by packed uint8
        # buffers plus a dequant ``@property``, with every packed /
        # scale slice carved from the pre-allocated SMHA arena above.
        # Without this step, the ~4.43 GB of self-attention QKV stacks
        # (40 SMHAs across the Helium + Depformer) would stay bf16 and
        # blow the Orin Nano budget. The dequant subclass is a real
        # subclass of moshi's class so downstream isinstance checks
        # keep working.
        swap_smha_to_int4(
            model,
            device=device,
            dtype=dtype,
            arena=_smha_arena,
        )
        _log_mem("post-swap-smha")

        # Swap matching Linear → Int4Linear. Per-module ``torch.empty``
        # path (no arena) — the ~600 small int4 Linear allocations
        # fit inside the caching allocator's existing expandable
        # segment without triggering any large growth step, since the
        # kept-bf16 arena and SMHA arena above already claimed the big
        # contiguous regions.
        swap_linears_to_int4(
            model,
            device=device,
            dtype=dtype,
        )
        _log_mem("post-swap-linears")

        # -- Shared dequant scratch --------------------------------------
        #
        # Pre-allocate ONE bf16 scratch buffer sized for the largest
        # Int4Linear / Int4SMHA module in the tree, and attach it to
        # every int4-swapped module as ``_int4_scratch``. The
        # per-module ``_dequant_weight`` / ``in_proj_weight`` property
        # then writes the dequanted weight directly into this shared
        # buffer instead of calling ``torch.empty`` on every dequant.
        #
        # Why this matters on the Orin Nano: the naive dequant path
        # allocates ~1.1 GB of transient bf16/int8/uint8 tensors per
        # SMHA dequant (lo + hi + unp + q + w), and on ~0.5 GB of
        # post-load free GPU memory that's enough to trip Tegra's
        # NVML assert inside ``(packed >> 4) & 0x0F`` on the SECOND
        # forward pass (the first forward is the warmup frame, which
        # manages to fit because its activations are smaller). With
        # the shared scratch, peak per-call transient drops to ~55 MB
        # of uint8 nibble-mask temporaries — comfortably within the
        # remaining budget.
        #
        # This MUST run AFTER both swap passes so every int4 module
        # is in place before we size the scratch.
        if _is_cuda:
            _scratch = attach_int4_dequant_scratch(
                model,
                device=device,
                dequant_dtype=dtype,
            )
            print(
                f"    [dequant-scratch] "
                f"shape=[{_scratch.max_out_f}, {_scratch.max_in_padded_group}]  "
                f"bytes={_scratch.byte_size() / 1e6:.1f}MB",
                flush=True,
            )
            _log_mem("post-dequant-scratch")

        # Materialize any remaining meta tensors. After
        # ``pre_materialize_kept_bf16`` and the two int4 swap passes,
        # what's left at ``meta`` is only non-float kept tensors
        # (e.g., int attention mask caches, bool flags) — the float
        # kept tensors are already carved from the kept-bf16 arena,
        # and the int4-swapped modules have their packed / scale /
        # bias buffers materialized directly by the swap installer.
        #
        # These residual tensors are tiny (<1 MB total on
        # PersonaPlex), so per-module ``torch.empty_like`` is fine and
        # doesn't contribute to nvmap pool fragmentation.
        #
        # We deliberately **do not** use ``nn.Module.to_empty(device=device)``
        # here. Despite its name, the stock implementation calls
        # ``_apply(lambda t: torch.empty_like(t, device=device))`` on
        # *every* parameter and buffer — including the ``Int4Linear.packed``
        # / ``Int4Linear.scale`` and ``SMHA._in_proj_packed`` buffers we
        # just allocated a moment ago. That temporarily doubles every
        # already-materialized int4 buffer, which on the Orin Nano 8 GB
        # budget trips OOM inside the ``to_empty`` walk before the
        # stream loader ever runs. Instead, walk the module tree
        # manually and only replace entries whose device is still
        # ``meta``.
        for _mod_name, _mod in model.named_modules():
            for _p_name, _p in list(_mod._parameters.items()):
                if _p is None or _p.device.type != "meta":
                    continue
                _mod._parameters[_p_name] = torch.nn.Parameter(
                    torch.empty_like(_p, device=device),
                    requires_grad=_p.requires_grad,
                )
            for _b_name, _b in list(_mod._buffers.items()):
                if _b is None or _b.device.type != "meta":
                    continue
                _mod._buffers[_b_name] = torch.empty_like(_b, device=device)

        # NOTE: we deliberately SKIP the stock ``model.to(dtype=dtype)``
        # cast that ``get_moshi_lm`` does. On the Jetson Orin Nano's
        # fragmented nvmap post-load pool, that single sweeping cast
        # double-allocates every floating tensor (source + dest) and
        # OOMs on the ~100-300 MB ``text_linear.weight`` / int4-scale
        # sub-casts. We don't need it because:
        #
        #   1. The meta-coercion loop above already landed every
        #      ``__init__``-time floating tensor (params + buffers,
        #      including ``text_linear.weight`` and ``out_norm``) at
        #      the target ``dtype`` at meta time, so the residual
        #      meta-materialize pass below creates them directly on
        #      cuda at the right dtype.
        #   2. The kept-bf16 arena tensors are already bf16.
        #   3. The int4 swap leaves ``packed`` uint8 alone (correct)
        #      and installs ``scale`` buffers as fp16 (also correct —
        #      the int4 dequant hot path does ``scale.to(dequant_dtype)``
        #      on every call so the fp16 → bf16 round-trip is folded
        #      into the matmul-local cast rather than a whole-model
        #      walk).
        #
        # If a future change introduces a non-target-dtype float tensor
        # somewhere (e.g., a new buffer registered *after* the meta-
        # coercion loop has already run), the first forward will raise
        # ``expected m1 and m2 to have the same dtype``. That's a loud
        # failure, not a silent correctness bug — which is what we
        # want, because the fix is always "cast that one buffer in
        # place when it's registered", not "sweep the whole model".

        # Stream-load the int4 checkpoint. ``strict_kept=False`` because
        # the LMModel state_dict contains a few extra buffers (rotary
        # caches, etc.) that don't roundtrip through the checkpoint.
        # The loader handles both packed-Linear and packed-SMHA keys.
        stream_load_int4_state_dict(
            model,
            weights_path,
            device=device,
            strict_packed=True,
            strict_kept=False,
        )

        model.eval()

        # Force cuBLAS handle + workspace creation NOW, while the
        # preseed pool still has slack. Without this priming, the very
        # first ``F.linear`` call on cuda during the second forward
        # tries to lazily create a cuBLAS handle on a ~0.3 GB free
        # budget and trips ``CUBLAS_STATUS_ALLOC_FAILED``.
        #
        # Running one tiny bf16 GEMM is enough — PyTorch caches the
        # handle on the current stream for reuse, and the workspace
        # allocation is retained by the caching allocator as a live
        # block so subsequent cuBLAS calls reuse it instead of re-
        # allocating. The tensors used here are ≤ 256 bytes each, so
        # they fit in any remaining free pool regardless of
        # fragmentation state.
        #
        # ``CUBLAS_WORKSPACE_CONFIG=:16:8`` (set in Dockerfile.orin)
        # caps the per-stream workspace at 128 KB, but cuBLAS still
        # allocates a ~20-50 MB handle-internal region on first
        # ``cublasCreate``. That allocation is the actual NVML-tripping
        # one on the second forward, and the eager prime moves it into
        # the build window where the pool is largest.
        if _is_cuda:
            try:
                _cublas_prime_a = torch.empty(
                    (8, 8), dtype=dtype, device=device
                )
                _cublas_prime_b = torch.empty(
                    (8, 8), dtype=dtype, device=device
                )
                _cublas_prime_out = _cublas_prime_a @ _cublas_prime_b
                del _cublas_prime_a, _cublas_prime_b, _cublas_prime_out
                torch.cuda.synchronize()
                _log_mem("post-cublas-prime")
            except Exception as _e:
                print(
                    f"    [cublas-prime] FAILED: {type(_e).__name__}: {_e}",
                    flush=True,
                )

        return model

    # ---- bf16 path (unchanged) -------------------------------------------
    return get_moshi_lm(
        weights_path,
        device=device,
        dtype=dtype,
        copy_missing_weights=copy_missing_weights,
    )


def load_audio_file(
    wav_path: str,
    *,
    sample_rate: int = 24_000,
) -> Any:
    """Load a WAV file and resample to Mimi's native rate.

    Thin wrapper around NVIDIA's ``moshi.models.lm.load_audio`` — kept in the
    shim so consumers never import ``moshi.*`` directly.

    Returns:
        A numpy float32 array of shape ``(channels, samples)`` at ``sample_rate``.
    """
    try:
        from moshi.models.lm import load_audio as _load_audio
    except ImportError as e:
        raise ImportError(
            "PersonaPlex: cannot import ``moshi.models.lm.load_audio``. "
            "Phase 1 requires the NVIDIA PersonaPlex fork of the moshi "
            "package."
        ) from e
    return _load_audio(wav_path, sample_rate)


def iter_user_audio_codes(
    mimi_codec: Any,
    waveform_or_path: Any,
    *,
    sample_rate: int | None = None,
    pad_last: bool = True,
) -> Any:
    """Yield per-frame ``[1, K, 1]`` user-audio Mimi codes from a waveform.

    Glues NVIDIA's ``_iterate_audio`` (frame-chunking) + ``encode_from_sphn``
    (batched encode) into a single generator suitable for feeding
    ``LMGen.step(input_tokens=...)`` one frame at a time.

    Args:
        mimi_codec: A ``MimiModel`` instance (typically a second copy kept for
            the user-audio encode side, since NVIDIA's ``offline.py`` keeps
            encoder and decoder streaming states separate).
        waveform_or_path: Either a path to a WAV file (str / Path), or a
            pre-loaded numpy / torch array of shape ``(C, T)`` at the target
            sample rate.
        sample_rate: Override for the target sample rate when loading from a
            path. Defaults to ``mimi_codec.sample_rate``.
        pad_last: Passed through to ``_iterate_audio``. Zero-pads the final
            chunk to the full frame width when ``True``.

    Yields:
        ``torch.LongTensor`` of shape ``[1, K, 1]`` per frame, where ``K`` is
        the number of codebooks the Mimi encoder emits (PersonaPlex Mimi
        uses ``K=8`` for the user-audio half).

    Notes:
        * ``LMGen.step`` takes a ``[B, dep_q_user=8, 1]`` tensor; this
          generator emits exactly that shape with ``B=1``.
        * The caller is responsible for entering streaming mode on the Mimi
          codec **before** iterating: ``mimi_codec.streaming_forever(1)``.
    """
    try:
        import numpy as np
        import torch
        from moshi.models.lm import (
            _iterate_audio as _iter_audio,
        )
        from moshi.models.lm import (
            encode_from_sphn as _encode_from_sphn,
        )
    except ImportError as e:
        raise ImportError(
            "PersonaPlex: cannot import user-audio iteration helpers from "
            "``moshi.models.lm``. Phase 1 requires the NVIDIA PersonaPlex "
            "fork of the moshi package."
        ) from e

    sr = sample_rate if sample_rate is not None else int(mimi_codec.sample_rate)
    frame_size = int(mimi_codec.sample_rate / mimi_codec.frame_rate)

    if isinstance(waveform_or_path, (str, bytes)) or hasattr(waveform_or_path, "__fspath__"):
        waveform = load_audio_file(str(waveform_or_path), sample_rate=sr)
    else:
        wf = waveform_or_path
        if isinstance(wf, torch.Tensor):
            wf = wf.detach().to("cpu").numpy()
        waveform = np.asarray(wf)
        if waveform.ndim == 1:
            waveform = waveform[None, :]
        assert waveform.ndim == 2, f"iter_user_audio_codes: expected (C, T) waveform, got shape {waveform.shape}"

    audio_iter = _iter_audio(waveform, sample_interval_size=frame_size, pad=pad_last)
    for encoded in _encode_from_sphn(mimi_codec, audio_iter, max_batch=1):
        # encoded: [1, K, F_frame] — typically F_frame == 1 since we feed
        # one frame-size chunk at a time. Yield each column separately to
        # keep the caller loop trivial.
        assert encoded.ndim == 3 and encoded.shape[0] == 1, encoded.shape
        for c in range(encoded.shape[-1]):
            yield encoded[:, :, c : c + 1].to(dtype=torch.long)


__all__ = [
    "LMModel",
    "LMGen",
    "MimiModel",
    "build_mimi_codec",
    "build_lm_model",
    "build_lm_gen",
    "get_silence_user_codes",
    "load_audio_file",
    "iter_user_audio_codes",
]
