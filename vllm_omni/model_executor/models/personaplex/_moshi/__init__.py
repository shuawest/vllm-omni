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
    "LMModel":  ("moshi.models.lm",          "LMModel"),
    "LMGen":    ("moshi.models.lm",          "LMGen"),
    "MimiModel":("moshi.models.compression", "MimiModel"),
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
        "PersonaPlex build_lm_gen requires lm_model to be in eval() mode; "
        "call lm_model.eval() before passing it in."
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

    Wraps NVIDIA's ``moshi.models.loaders.get_moshi_lm``, which hardcodes the
    PersonaPlex 7B v1 hyperparameters (including ``dep_q=16``) and applies
    the two mandatory weight patches:

    1. Depformer ``self_attn`` in/out projection shape expand (``[1, 1, D, 3D]``
       → ``[dep_q, 1, D, 3D]`` via ``torch.concat`` of per-step slices).
    2. Copy keys ``0..7 → 8..15`` for ``depformer_in``, ``depformer_emb``,
       ``linears``, and the depformer gating/attention projections, so that
       the user-audio half of the dual-stream layer stack inherits the
       trained Moshi-audio weights.

    These patches must happen **before** ``load_state_dict`` is called with
    ``strict=False, assign=True``; ``get_moshi_lm`` handles the sequencing
    correctly. We prefer calling it over reimplementing the patches here.

    Args:
        weights_path: Absolute path to the main ``model.safetensors`` file
            in the PersonaPlex checkpoint directory.
        device: Torch device for the model.
        dtype: Torch dtype; defaults to ``torch.bfloat16`` to match NVIDIA's
            reference deployment.
        copy_missing_weights: Forwarded to ``get_moshi_lm``. Leave at
            ``True`` to get the 0..7 → 8..15 patch.

    Returns:
        A ready-to-call ``LMModel`` instance.
    """
    try:
        import torch

        from moshi.models.loaders import get_moshi_lm
    except ImportError as e:
        raise ImportError(
            "PersonaPlex: cannot import ``moshi.models.loaders.get_moshi_lm``. "
            "Phase 1 requires the NVIDIA PersonaPlex fork of the moshi "
            "package. See design/personaplex/12-dgxe-findings.md."
        ) from e

    if dtype is None:
        dtype = torch.bfloat16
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
        assert waveform.ndim == 2, (
            f"iter_user_audio_codes: expected (C, T) waveform, got shape {waveform.shape}"
        )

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
