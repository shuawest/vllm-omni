"""PersonaPlex int4 runtime support — Int4Linear + stream-loader.

This module is the runtime companion to
``design/personaplex/scripts/quantize_personaplex_int4.py``. It provides:

1. :class:`Int4Linear` — a drop-in ``nn.Linear`` replacement that holds
   packed uint8 weights + fp16 per-group scales and dequantizes inside
   ``forward``. This is the naive-but-correct baseline; a fused packed
   matmul kernel can replace the ``torch.matmul(x, W_deq.t())`` line
   without changing the module interface.

2. :func:`swap_linears_to_int4` — walks an existing ``nn.Module`` tree,
   replaces every ``nn.Linear`` under a predicate with an uninitialized
   :class:`Int4Linear` (no weight copy yet). Intended to run on the
   "meta" device skeleton produced by a meta-init of ``LMModel`` so
   that bf16 weights are **never** allocated — critical for Orin's
   8 GB budget.

3. :func:`stream_load_int4_state_dict` — reads
   ``model.int4.safetensors`` key-by-key (via ``safe_open``) and
   copies packed buffers into the matching :class:`Int4Linear`
   modules. Non-packed tensors (1-D norms, embeddings, output heads)
   are routed into regular ``nn.Linear`` / ``nn.Embedding`` /
   ``nn.Parameter`` slots.

See also
--------
- ``_moshi/__init__.py::build_lm_model`` — dispatches to this module
  when ``dtype="int4"`` or when the weights path ends in
  ``.int4.safetensors``.
- ``design/personaplex/07-quantization-orin.md`` — design rationale.
- ``design/personaplex/13-quant-fit-check.md`` — measured footprint.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open


# -- Format constants --------------------------------------------------------

QUANT_FORMAT = "int4_g128_sym_v1"
GROUP_SIZE = 128


# -- Int4Linear --------------------------------------------------------------


class Int4Linear(nn.Module):
    """Weight-only int4 group-sym linear layer.

    Storage:
        ``packed`` : uint8   [out_features, ceil(in_features / 2)]
                     two 4-bit unsigned values per byte, low nibble first.
        ``scale``  : float16 [out_features, ceil(in_features / GROUP_SIZE)]
                     per-(row, group) symmetric scale; dequant is
                     ``(unpacked_u4 - 8) * scale``.
        ``bias``   : float  [out_features] or None

    The dequant-in-forward path is intentionally simple; replace with a
    fused packed-matmul kernel (bitsandbytes Linear4bit, marlin, or
    hand-written Triton) when runtime speed matters.
    """

    __constants__ = ["in_features", "out_features", "group_size", "has_bias"]

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        group_size: int = GROUP_SIZE,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.dequant_dtype = dtype  # dtype used for the dequantized bf16 matmul

        # Compute packed storage shape.
        pad_in = (-self.in_features) % 2
        self._in_padded = self.in_features + pad_in
        n_groups = (self._in_padded + group_size - 1) // group_size
        self._in_padded_group = n_groups * group_size

        self.register_buffer(
            "packed",
            torch.empty(
                (self.out_features, self._in_padded // 2),
                dtype=torch.uint8,
                device=device,
            ),
        )
        self.register_buffer(
            "scale",
            torch.empty(
                (self.out_features, n_groups),
                dtype=torch.float16,
                device=device,
            ),
        )
        self.has_bias = bool(bias)
        if bias:
            # Bias is small; bf16 is fine and matches the dequant dtype.
            self.bias = nn.Parameter(
                torch.zeros(self.out_features, dtype=dtype, device=device)
            )
        else:
            self.register_parameter("bias", None)

    # -- Dequant forward -----------------------------------------------------

    def _dequant_weight(self) -> torch.Tensor:
        """Return the full [out, in] dequantized weight in ``dequant_dtype``."""
        packed = self.packed
        scale = self.scale
        out_f = self.out_features
        in_f = self.in_features

        # Unpack two nibbles per byte.
        lo = packed & 0x0F
        hi = (packed >> 4) & 0x0F
        # Interleave lo/hi into full-width tensor.
        # Use an intermediate int8 buffer so subtraction doesn't under/overflow.
        unp = torch.empty(
            (out_f, self._in_padded),
            dtype=torch.int8,
            device=packed.device,
        )
        unp[:, 0::2] = lo.to(torch.int8)
        unp[:, 1::2] = hi.to(torch.int8)
        # Shift to signed range [-8, 7].
        q = unp.to(self.dequant_dtype) - 8.0
        # Expand scale across its group.
        # scale: [out, n_groups] -> broadcast over group.
        n_groups = scale.shape[1]
        # Pad q up to group boundary if needed (group_size divides in_padded
        # for group=128 and all PersonaPlex shapes, but be defensive).
        if self._in_padded_group != self._in_padded:
            pad = self._in_padded_group - self._in_padded
            q = torch.nn.functional.pad(q, (0, pad))
        q = q.reshape(out_f, n_groups, self.group_size)
        w = q * scale.to(self.dequant_dtype).unsqueeze(-1)
        w = w.reshape(out_f, self._in_padded_group)
        return w[:, : self.in_features]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._dequant_weight()
        out = torch.nn.functional.linear(x.to(w.dtype), w, self.bias)
        return out

    # -- Helpers for the loader ---------------------------------------------

    def copy_packed_(
        self,
        packed: torch.Tensor,
        scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        """Copy packed weights + scales from a state-dict into this module.

        Shapes must match exactly. This is a no-alloc, memcpy-style path
        used by :func:`stream_load_int4_state_dict`.
        """
        assert packed.shape == self.packed.shape, (
            f"Int4Linear.copy_packed_: packed shape {tuple(packed.shape)} "
            f"!= buffer shape {tuple(self.packed.shape)}"
        )
        assert scale.shape == self.scale.shape, (
            f"Int4Linear.copy_packed_: scale shape {tuple(scale.shape)} "
            f"!= buffer shape {tuple(self.scale.shape)}"
        )
        self.packed.copy_(packed.to(self.packed.dtype))
        self.scale.copy_(scale.to(self.scale.dtype))
        if bias is not None and self.bias is not None:
            assert bias.shape == self.bias.shape
            self.bias.data.copy_(bias.to(self.bias.dtype))

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"group_size={self.group_size}, bias={self.has_bias}"
        )


# -- Swap helper -------------------------------------------------------------


def _default_should_quantize(name: str, module: nn.Linear) -> bool:
    """Default predicate matching the offline quantizer's ``should_quant``."""
    # Don't quantize anything that isn't a real 2-D Linear.
    if not isinstance(module, nn.Linear):
        return False
    # Depformer embeddings and output heads live in ``depformer_emb`` /
    # ``depformer_text_emb`` / ``linears`` / ``text_linear`` — never match
    # this predicate because we look up by submodule position, but keep the
    # name-based guard for defence-in-depth.
    skip_prefixes = (
        "emb.",
        "text_emb.",
        "depformer_emb.",
        "depformer_text_emb.",
        "text_linear",
        "linears.",
    )
    for p in skip_prefixes:
        if name.startswith(p) or f".{p}" in name:
            return False
    return True


def swap_linears_to_int4(
    root: nn.Module,
    *,
    should_quantize: Callable[[str, nn.Linear], bool] = _default_should_quantize,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    group_size: int = GROUP_SIZE,
) -> list[str]:
    """Walk ``root`` and replace matching ``nn.Linear`` with :class:`Int4Linear`.

    The replacement modules are **uninitialized** — their ``packed`` and
    ``scale`` buffers are allocated but not filled; a subsequent call to
    :func:`stream_load_int4_state_dict` must load real data into them
    before any forward pass.

    Returns the list of fully-qualified module names that were swapped.
    """
    swapped: list[str] = []

    # Walk via the parent pattern so we can call setattr on the parent.
    def _recurse(parent: nn.Module, prefix: str):
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear) and should_quantize(full_name, child):
                new = Int4Linear(
                    in_features=child.in_features,
                    out_features=child.out_features,
                    bias=child.bias is not None,
                    group_size=group_size,
                    device=device,
                    dtype=dtype,
                )
                setattr(parent, child_name, new)
                swapped.append(full_name)
                # Drop the original bf16 weight tensor immediately to free
                # memory; on Orin this matters because the host pool is tiny.
                del child
            else:
                _recurse(child, full_name)

    _recurse(root, "")
    return swapped


# -- Stream loader -----------------------------------------------------------


def read_int4_metadata(path: str) -> dict[str, str]:
    """Read only the safetensors metadata dict from an int4 file.

    Used by the dispatcher in ``_moshi/__init__.py`` to decide whether
    to go through the int4 loader or the bf16 loader.
    """
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    return dict(meta)


def is_int4_checkpoint(path: str) -> bool:
    """Return True if ``path`` points at an int4 checkpoint we understand."""
    try:
        meta = read_int4_metadata(path)
    except Exception:
        return False
    return meta.get("quant.format") == QUANT_FORMAT


def stream_load_int4_state_dict(
    module: nn.Module,
    path: str,
    *,
    device: torch.device | str = "cpu",
    strict_packed: bool = True,
    strict_kept: bool = False,
    key_remap: Callable[[str], str] | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Load an int4 checkpoint into ``module`` without bf16 materialization.

    Args:
        module: The LMModel skeleton, with :class:`Int4Linear` modules
            already in place at positions matching the packed keys.
        path: Path to ``model.int4.safetensors``.
        device: Target device for the loaded tensors (should match the
            module's device).
        strict_packed: If True, raise on any packed key whose target
            module is not an :class:`Int4Linear`.
        strict_kept: If True, raise on any kept-bf16 key that has no
            target in ``module.state_dict``. Default False because
            Kyutai-style LMModels carry a few extra buffers (positional
            cache, rotary tables) that don't roundtrip through state_dict.
        key_remap: Optional name mapping, applied to both packed and
            kept keys. Use this to bridge between the checkpoint's
            flat Kyutai key namespace and a wrapper module's nested
            attribute tree (e.g. ``"transformer.layers.0.x" ->
            "main_decoder.transformer.layers.0.x"``).
        verbose: Chatty logging.

    Returns a stats dict with ``num_packed``, ``num_kept``, ``missing``,
    ``unexpected``.
    """
    if key_remap is None:
        key_remap = lambda k: k

    # Build a lookup for the module tree.
    #
    # * int4 modules: dict name -> Int4Linear
    # * kept state-dict slots: names as listed by module.state_dict()
    int4_modules: dict[str, Int4Linear] = {}
    for mname, m in module.named_modules():
        if isinstance(m, Int4Linear):
            int4_modules[mname] = m

    sd = module.state_dict()

    with safe_open(path, framework="pt", device=str(device)) as f:
        meta = f.metadata() or {}
        if meta.get("quant.format") != QUANT_FORMAT:
            raise ValueError(
                f"stream_load_int4_state_dict: {path!r} has quant.format="
                f"{meta.get('quant.format')!r}, expected {QUANT_FORMAT!r}"
            )
        group = int(meta.get("quant.group", GROUP_SIZE))
        packed_keys = [k for k in meta.get("quant.packed_keys", "").split(",") if k]
        kept_keys = [k for k in meta.get("quant.kept_bf16_keys", "").split(",") if k]

        stats = {
            "num_packed": 0,
            "num_kept": 0,
            "missing_packed": [],
            "missing_kept": [],
            "unexpected_keys": [],
            "group": group,
        }

        # -- Packed tensors → Int4Linear.copy_packed_ ------------------------
        for orig_key in packed_keys:
            remapped = key_remap(orig_key)
            # Packed key always points at a `.weight` of an nn.Linear that
            # has been swapped to Int4Linear. The module name is the Linear
            # parent (strip the trailing ".weight").
            if not remapped.endswith(".weight"):
                raise ValueError(
                    f"packed key {orig_key!r} (remapped {remapped!r}) does not end with '.weight'"
                )
            mod_name = remapped[: -len(".weight")]
            target = int4_modules.get(mod_name)
            if target is None:
                msg = (
                    f"stream_load_int4_state_dict: no Int4Linear at "
                    f"{mod_name!r} (from packed key {orig_key!r})"
                )
                if strict_packed:
                    raise KeyError(msg)
                stats["missing_packed"].append(mod_name)
                continue

            packed = f.get_tensor(f"{orig_key}.q")
            scale = f.get_tensor(f"{orig_key}.scale")

            # Bias (if any) is stored under the kept-bf16 namespace with
            # the same key name but ending in ``.bias``. We don't look it
            # up here — the kept-tensor loop below will copy it via the
            # regular state_dict path.
            target.copy_packed_(packed, scale)
            stats["num_packed"] += 1
            if verbose:
                print(f"  [int4] {mod_name}: {tuple(packed.shape)} u8 + "
                      f"{tuple(scale.shape)} f16")

        # -- Kept bf16 tensors → module state_dict ---------------------------
        for orig_key in kept_keys:
            remapped = key_remap(orig_key)
            t = f.get_tensor(orig_key)
            if remapped not in sd:
                if strict_kept:
                    raise KeyError(
                        f"stream_load_int4_state_dict: kept key {orig_key!r} "
                        f"(remapped {remapped!r}) not in state_dict"
                    )
                stats["missing_kept"].append(remapped)
                continue
            sd[remapped].copy_(t.to(sd[remapped].dtype))
            stats["num_kept"] += 1

    if verbose:
        print(f"  packed={stats['num_packed']} kept={stats['num_kept']} "
              f"missing_packed={len(stats['missing_packed'])} "
              f"missing_kept={len(stats['missing_kept'])}")

    return stats


__all__ = [
    "QUANT_FORMAT",
    "GROUP_SIZE",
    "Int4Linear",
    "swap_linears_to_int4",
    "stream_load_int4_state_dict",
    "read_int4_metadata",
    "is_int4_checkpoint",
]
