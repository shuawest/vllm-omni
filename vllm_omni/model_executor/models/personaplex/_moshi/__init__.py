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


__all__ = [
    "LMModel",
    "LMGen",
    "MimiModel",
    "build_mimi_codec",
    "build_lm_model",
]
