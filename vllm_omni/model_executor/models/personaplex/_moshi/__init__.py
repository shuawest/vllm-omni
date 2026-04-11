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
        is_int4_checkpoint,
        plan_int4_arena,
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
        model = LMModel(device="meta", dtype=dtype, **lm_kwargs)

        # Plan the int4 arena up front. ``plan_int4_arena`` walks the
        # meta skeleton and sums the packed/scale footprint that the two
        # swap passes below would allocate. We then construct a single
        # :class:`Int4Arena` holding two contiguous device tensors and
        # thread it through both swaps so every Int4Linear / int4-SMHA
        # buffer becomes a ``narrow``+``view`` into the shared arena.
        #
        # Why it matters on Jetson Orin: the default per-module path
        # issues ~1,100 ``torch.empty`` calls, which fragments the
        # nvmap sysmem page pool enough that the subsequent kept-bf16
        # materialization trips ENOMEM ~260 MB short of its own budget.
        # See :class:`Int4Arena`'s docstring for the measured numbers.
        #
        # ``scale_dtype=dtype`` keeps the scale arena in bf16 so the
        # later ``model.to(dtype=dtype)`` cast is a no-op on the scale
        # views and doesn't tear down the arena.
        _packed_bytes, _scale_elems = plan_int4_arena(
            model,
            group_size=_INT4_GROUP_SIZE,
        )
        _int4_arena = Int4Arena(
            device=device,
            packed_bytes=_packed_bytes,
            scale_elems=_scale_elems,
            scale_dtype=dtype,
        )

        # Swap matching Linear → Int4Linear (packed buffers carved out
        # of the shared arena). Pass ``dtype`` so Int4Linear.bias and
        # the dequant output match the rest of the model.
        swap_linears_to_int4(
            model,
            device=device,
            dtype=dtype,
            arena=_int4_arena,
        )

        # Class-promote every moshi StreamingMultiheadAttention so its
        # ``in_proj_weight`` Parameter is replaced by packed uint8 buffers
        # plus a dequant ``@property``. Without this step, the ~4.43 GB
        # of self-attention QKV stacks (40 SMHAs across the Helium +
        # Depformer) would stay bf16 and blow the Orin Nano budget.
        # The dequant subclass is a real subclass of moshi's class so
        # downstream isinstance checks keep working. Packed/scale
        # buffers are carved from the same shared arena.
        swap_smha_to_int4(
            model,
            device=device,
            dtype=dtype,
            arena=_int4_arena,
        )

        # Materialize the remaining meta tensors (embeddings, norms,
        # output heads, non-quantized Linears like text_linear and
        # linears.*) as empty buffers on the real device.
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

        # Match moshi's ``get_moshi_lm`` convention: cast every float /
        # complex tensor to ``dtype``. This is necessary because LMModel
        # constructs ``text_linear`` and ``out_norm`` via
        # ``torch.nn.Linear(...)`` / ``create_norm_fn(...)`` *without*
        # forwarding the ``dtype`` kwarg, so after the meta-init above
        # they still live at ``torch.get_default_dtype()`` (typically
        # float32). Without this cast, ``text_linear(transformer_out)``
        # raises ``expected m1 and m2 to have the same dtype`` as soon
        # as the text head runs.
        #
        # ``Tensor.to(dtype=...)`` only touches floating / complex
        # tensors, so the Int4Linear ``packed`` uint8 buffers and the
        # SMHA ``_in_proj_packed`` buffers are left alone. The fp16
        # scale buffers are converted to bf16, but the dequant math
        # already casts through ``scale.to(dequant_dtype)`` so the
        # result is identical modulo a negligible round-trip.
        model.to(dtype=dtype)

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
