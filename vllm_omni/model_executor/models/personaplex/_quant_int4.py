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

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open

# -- Format constants --------------------------------------------------------

QUANT_FORMAT = "int4_g128_sym_v1"
GROUP_SIZE = 128


# -- Int4Arena ---------------------------------------------------------------
#
# Background. On Jetson Orin Nano, ``swap_linears_to_int4`` +
# ``swap_smha_to_int4`` on PersonaPlex-7B calls ``torch.empty`` roughly
# 1,100 times across Int4Linear.packed / .scale / .bias buffers and
# SMHA ._in_proj_packed / ._in_proj_scale buffers. Each call is routed
# through the PyTorch CUDA caching allocator, which on Tegra is backed
# by nvmap sysmem pool pages. Per-tensor rounding to the allocator's
# block quantum plus the nvmap page-pool refill pattern fragments the
# pool enough that a subsequent contiguous allocation for a
# ~260 MB kept-bf16 embedding fails with ~1.4 GB nominally free.
#
# Measured budget on a fresh boot (GUI up) with default per-module
# allocation:
#
#     post LMModel(meta):         free=4.82 GB
#     post swap_linears_to_int4:  free=1.98 GB   (2.84 GB consumed)
#     post swap_smha_to_int4:     free=0.94 GB   (1.04 GB consumed)
#     kept-bf16 materialization:  needs 0.66 GB, OOMs inside torch.empty_like
#
# Int4Arena fixes this by pre-computing the total packed/scale footprint
# for the tree and allocating exactly **two** contiguous CUDA tensors:
# one big uint8 buffer for all packed weights and one big
# ``dequant_dtype`` buffer for all per-group scales. Individual
# Int4Linear / int4-SMHA buffers are then ``narrow``+``view`` slices
# into those arenas. The net effect:
#
#   * ``torch.empty`` call count drops from ~1,100 to 2.
#   * The nvmap pool sees two large contiguous allocations instead of
#     hundreds of small ones, so the remaining address space stays
#     un-fragmented.
#   * Kept-bf16 allocations after the swap land in clean contiguous
#     holes instead of tripping ENOMEM.
#
# The scale arena is deliberately allocated in ``dequant_dtype`` (bf16
# on the PersonaPlex path) rather than fp16. This is strictly so the
# subsequent ``model.to(dtype=bf16)`` call is a no-op on scale buffers
# and doesn't tear down the arena view by creating fresh standalone
# bf16 tensors. Dequant math already casts through
# ``scale.to(dequant_dtype)`` before use, so the on-disk fp16 format
# and the in-memory bf16 arena are equivalent modulo one well-defined
# conversion at stream-load time.


class Int4Arena:
    """Single-block allocation pool for Int4Linear / int4-SMHA buffers.

    Holds exactly two contiguous CUDA (or CPU) tensors — one ``uint8``
    arena for packed weights and one ``scale_dtype`` arena for per-group
    scales — and hands out ``narrow``+``view`` slices via
    :meth:`alloc_packed` and :meth:`alloc_scale`.

    Sizing is caller-responsibility: use :func:`plan_int4_arena` to
    compute the required ``packed_bytes`` and ``scale_elems`` for a
    given module tree before constructing the arena.

    The arena itself knows nothing about Int4Linear or SMHA; it's just
    a bump allocator over two big tensors. All the shape-matching lives
    in the callers.

    Notes
    -----
    * ``alloc_packed`` and ``alloc_scale`` raise ``RuntimeError`` if the
      allocation would exceed the arena's capacity. This is a safety
      net against a module being added between :func:`plan_int4_arena`
      and the actual swap; it should never fire in normal use.
    * The returned tensors share storage with the backing arena. Freeing
      them doesn't free arena memory — the whole arena is released when
      the ``Int4Arena`` instance (and every sub-view registered as a
      module buffer) goes out of scope.
    """

    def __init__(
        self,
        *,
        device: torch.device | str | None,
        packed_bytes: int,
        scale_elems: int,
        scale_dtype: torch.dtype = torch.bfloat16,
    ):
        self.device = torch.device(device) if device is not None else None
        self.scale_dtype = scale_dtype
        self._packed = torch.empty(
            packed_bytes,
            dtype=torch.uint8,
            device=self.device,
        )
        self._scale = torch.empty(
            scale_elems,
            dtype=scale_dtype,
            device=self.device,
        )
        self._packed_off = 0
        self._scale_off = 0
        self._packed_capacity = int(packed_bytes)
        self._scale_capacity = int(scale_elems)

    def alloc_packed(self, shape: tuple[int, int]) -> torch.Tensor:
        """Carve a ``[out_f, packed_cols]`` uint8 view out of the packed arena."""
        out_f, packed_cols = int(shape[0]), int(shape[1])
        n = out_f * packed_cols
        if self._packed_off + n > self._packed_capacity:
            raise RuntimeError(
                f"Int4Arena: packed allocation of {n} bytes would exceed "
                f"capacity ({self._packed_off + n} > {self._packed_capacity}). "
                f"plan_int4_arena miscounted or a new module was added after the plan."
            )
        view = self._packed.narrow(0, self._packed_off, n).view(out_f, packed_cols)
        self._packed_off += n
        return view

    def alloc_scale(self, shape: tuple[int, int]) -> torch.Tensor:
        """Carve a ``[out_f, n_groups]`` scale view out of the scale arena."""
        out_f, n_groups = int(shape[0]), int(shape[1])
        n = out_f * n_groups
        if self._scale_off + n > self._scale_capacity:
            raise RuntimeError(
                f"Int4Arena: scale allocation of {n} elems would exceed "
                f"capacity ({self._scale_off + n} > {self._scale_capacity})."
            )
        view = self._scale.narrow(0, self._scale_off, n).view(out_f, n_groups)
        self._scale_off += n
        return view

    def stats(self) -> dict[str, int]:
        """Return used / total allocation counts for diagnostic logging."""
        return {
            "packed_capacity_bytes": self._packed_capacity,
            "packed_used_bytes": self._packed_off,
            "scale_capacity_elems": self._scale_capacity,
            "scale_used_elems": self._scale_off,
        }


def plan_int4_arena(
    root: nn.Module,
    *,
    should_quantize: "Callable[[str, nn.Linear], bool] | None" = None,
    group_size: int = GROUP_SIZE,
) -> tuple[int, int]:
    """Compute ``(packed_bytes, scale_elems)`` required by an int4 swap.

    Walks the module tree once without touching any storage and sums
    up the packed/scale buffer sizes that :func:`swap_linears_to_int4`
    and :func:`swap_smha_to_int4` would allocate for it. Intended as
    the sizing pass before constructing an :class:`Int4Arena`.

    SMHAs are included only if moshi is importable; callers on
    CPU-only test environments (where moshi isn't installed) get just
    the Linear contribution, which is the only thing those tests
    quantize anyway.

    Safe to call on a module whose tensors live on ``meta`` — only
    shape metadata is consulted.
    """
    if should_quantize is None:
        should_quantize = _default_should_quantize

    packed_bytes = 0
    scale_elems = 0

    # --- Linear pass --------------------------------------------------------
    for name, m in root.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        if not should_quantize(name, m):
            continue
        out_f = int(m.out_features)
        in_f = int(m.in_features)
        pad_in = (-in_f) % 2
        in_padded = in_f + pad_in
        n_groups = (in_padded + group_size - 1) // group_size
        packed_bytes += out_f * (in_padded // 2)
        scale_elems += out_f * n_groups

    # --- SMHA pass (moshi-only) --------------------------------------------
    try:
        from moshi.modules.transformer import StreamingMultiheadAttention
    except ImportError:
        return packed_bytes, scale_elems

    for name, m in root.named_modules():
        if not isinstance(m, StreamingMultiheadAttention):
            continue
        w = m._parameters.get("in_proj_weight", None)
        if w is None:
            w = getattr(m, "in_proj_weight", None)
        if w is None:
            continue
        out_f, in_f = int(w.shape[0]), int(w.shape[1])
        pad_in = (-in_f) % 2
        in_padded = in_f + pad_in
        n_groups = (in_padded + group_size - 1) // group_size
        packed_bytes += out_f * (in_padded // 2)
        scale_elems += out_f * n_groups

    return packed_bytes, scale_elems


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
        arena: "Int4Arena | None" = None,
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

        # Allocate packed/scale buffers. If an ``Int4Arena`` is supplied
        # (the Jetson Orin path), carve sub-views out of the shared
        # arena to avoid per-module ``torch.empty`` calls that fragment
        # the nvmap pool. Otherwise fall back to per-module allocation
        # so CPU-only unit tests and the standalone quantizer smoke
        # tests keep working unchanged.
        if arena is not None:
            packed_t = arena.alloc_packed((self.out_features, self._in_padded // 2))
            scale_t = arena.alloc_scale((self.out_features, n_groups))
        else:
            packed_t = torch.empty(
                (self.out_features, self._in_padded // 2),
                dtype=torch.uint8,
                device=device,
            )
            scale_t = torch.empty(
                (self.out_features, n_groups),
                dtype=torch.float16,
                device=device,
            )
        self.register_buffer("packed", packed_t)
        self.register_buffer("scale", scale_t)
        self.has_bias = bool(bias)
        if bias:
            # Bias is small; bf16 is fine and matches the dequant dtype.
            self.bias = nn.Parameter(torch.zeros(self.out_features, dtype=dtype, device=device))
        else:
            self.register_parameter("bias", None)

    # -- Dequant forward -----------------------------------------------------

    @property
    def weight(self) -> torch.Tensor:
        """Return the dequantized weight tensor.

        Some moshi modules (notably ``ActivationGating`` in
        ``moshi/modules/gating.py``) reach into ``linear.weight``
        directly and pass it into a compiled kernel instead of going
        through ``Linear.forward``. Exposing ``weight`` as a property
        that calls :meth:`_dequant_weight` keeps those call sites
        working unchanged — at the cost of one dequant per access.
        For the gating FFN this fires twice per transformer block per
        token, which is the same frequency ``forward()`` would have
        triggered a dequant anyway, so there's no extra overhead.
        """
        return self._dequant_weight()

    def _dequant_weight(self) -> torch.Tensor:
        """Return the full [out, in] dequantized weight in ``dequant_dtype``."""
        packed = self.packed
        scale = self.scale
        out_f = self.out_features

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
            f"Int4Linear.copy_packed_: packed shape {tuple(packed.shape)} != buffer shape {tuple(self.packed.shape)}"
        )
        assert scale.shape == self.scale.shape, (
            f"Int4Linear.copy_packed_: scale shape {tuple(scale.shape)} != buffer shape {tuple(self.scale.shape)}"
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
    arena: "Int4Arena | None" = None,
) -> list[str]:
    """Walk ``root`` and replace matching ``nn.Linear`` with :class:`Int4Linear`.

    The replacement modules are **uninitialized** — their ``packed`` and
    ``scale`` buffers are allocated but not filled; a subsequent call to
    :func:`stream_load_int4_state_dict` must load real data into them
    before any forward pass.

    If ``arena`` is supplied, packed/scale buffers are carved out of
    the shared arena instead of allocated per-module. The caller is
    responsible for sizing the arena via :func:`plan_int4_arena`
    (which should include the SMHA contribution too, so the same arena
    can be passed to :func:`swap_smha_to_int4` in a second pass).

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
                    arena=arena,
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


# -- Int4 StreamingMultiheadAttention ---------------------------------------
#
# Background. moshi's transformer doesn't use ``nn.MultiheadAttention``; it
# defines a custom ``StreamingMultiheadAttention`` (SMHA) class whose
# ``in_proj_weight`` is a plain ``nn.Parameter`` *attribute* (a reference to
# a never-attached ``nn.Linear.weight``). The SMHA forward then calls
# ``F.linear(query, self.in_proj_weight)`` (or ``multi_linear(...,
# self.in_proj_weight, ...)`` for the depformer's per-step weight stack).
#
# Because there is no Linear submodule, our ``swap_linears_to_int4`` walker
# can't reach it. Without packing this Parameter, the in_proj projections
# stay bf16 and consume ~4.43 GB on PersonaPlex — enough on its own to
# blow the Orin Nano 8 GB budget. See ``13-quant-fit-check.md`` for the
# numbers.
#
# Strategy. We hot-swap the *instance class* of every SMHA from
# ``StreamingMultiheadAttention`` to a subclass that:
#
#   1. Stores ``_in_proj_packed`` (uint8) and ``_in_proj_scale`` (fp16) as
#      buffers (no Parameter for in_proj_weight at all).
#   2. Exposes ``in_proj_weight`` as a ``@property`` that dequantizes to
#      bf16 on read. Because ``@property`` is a data descriptor, it
#      shadows ``nn.Module.__getattr__``'s lookup into ``_parameters``,
#      so all existing call sites
#      (``F.linear(query, self.in_proj_weight)`` and ``multi_linear(...,
#      self.in_proj_weight, ...)``) keep working unchanged — they just
#      see a freshly-dequanted bf16 tensor each call.
#   3. Overrides ``_init_streaming_state`` to read device + dtype from
#      the packed buffer + the recorded compute dtype, instead of
#      hitting ``self.in_proj_weight.device`` (which would trigger a
#      full dequant just to look at metadata).
#
# Class promotion (``m.__class__ = Int4StreamingMHA``) is the standard
# Python idiom for "promote this instance to a subclass without
# touching its data layout". The hard constraint Python enforces
# (``object layout differs``) is that the new class must have the
# *same C-level layout* as the old class — same ``__basicsize__``,
# same ``__itemsize__``, no extra ``__slots__``. The simplest way to
# guarantee this is to make the int4 subclass derive from
# ``StreamingMultiheadAttention`` only (not from a separate mixin
# whose own ``object`` ancestor would change layout) and inject the
# overrides into its class dict at construction time.


# -- Free functions used as the int4 subclass's method overrides ------------
#
# These are module-level so they have a stable identity (useful for
# debugging / coverage) and so the subclass cache below can keep them
# uniformly across all base classes. They're written to be called as
# bound methods on the int4-promoted SMHA instance.


def _int4_smha_in_proj_weight(self) -> torch.Tensor:
    """Dequantize the packed in_proj weight to ``[out, in]`` bf16.

    Installed as a ``@property`` on the dynamic int4 subclass. Called
    once per ``F.linear`` / ``multi_linear`` invocation. The dequant
    cost dominates the depformer self-attention forward (the depformer
    calls this 16× per audio frame because of ``weights_per_step``),
    so this is the obvious place to drop a fused Triton kernel later.
    """
    packed = self._in_proj_packed
    scale = self._in_proj_scale
    out_f = self._in_proj_out_features
    in_padded = self._in_proj_in_padded
    n_groups = self._in_proj_n_groups
    group = self._in_proj_group_size
    dequant_dtype = self._in_proj_dequant_dtype

    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    unp = torch.empty(
        (out_f, in_padded),
        dtype=torch.int8,
        device=packed.device,
    )
    unp[:, 0::2] = lo.to(torch.int8)
    unp[:, 1::2] = hi.to(torch.int8)
    q = unp.to(dequant_dtype) - 8.0
    in_padded_group = n_groups * group
    if in_padded_group != in_padded:
        pad = in_padded_group - in_padded
        q = torch.nn.functional.pad(q, (0, pad))
    q = q.reshape(out_f, n_groups, group)
    w = q * scale.to(dequant_dtype).unsqueeze(-1)
    w = w.reshape(out_f, in_padded_group)
    return w[:, : self._in_proj_in_features]


def _int4_smha_init_streaming_state(self, batch_size: int):
    """Override to avoid dequantizing in_proj_weight just to read device/dtype.

    moshi's stock implementation does ``device =
    self.in_proj_weight.device`` and ``dtype = self.in_proj_weight.dtype``,
    which would trigger a full dequant on every streaming-state init.
    We read those from the packed buffer + the recorded compute dtype
    instead. The rest of the init logic is identical to the parent.
    """
    # Both _MHAState and RingKVCache live in moshi.modules.transformer
    # in the PersonaPlex fork. Local import keeps this module importable
    # in CPU-only test envs without moshi installed.
    from moshi.modules.transformer import RingKVCache, _MHAState

    if self.context is None:
        if self.weights_per_step:
            capacity = self.weights_per_step
        else:
            raise RuntimeError("Cannot create a streaming KVCache without a context to estimate capacity.")
    else:
        capacity = self.context
    device = self._in_proj_packed.device
    dtype = self._in_proj_dequant_dtype
    dim_per_head = self.embed_dim // self.num_heads
    kv_cache = RingKVCache(batch_size, self.num_heads, dim_per_head, capacity, device, dtype)
    return _MHAState(
        kv_cache,
        offset=torch.zeros(1, device=device, dtype=torch.long),
        offset_cpu=0,
    )


# Cache for the dynamic subclass so we only build it once per (base_cls).
_int4_smha_cls_cache: dict[type, type] = {}


def _get_int4_smha_subclass(base_cls: type) -> type:
    """Build (or fetch from cache) a layout-compatible int4 subclass.

    The new class is ``type(f"Int4{base_cls.__name__}", (base_cls,), {...})``
    — derived from ``base_cls`` only, so its C-level layout matches
    ``base_cls`` exactly and ``instance.__class__ = int4_cls`` is legal.
    The overrides are injected as a class dict.
    """
    cached = _int4_smha_cls_cache.get(base_cls)
    if cached is not None:
        return cached
    cls_dict = {
        "__module__": __name__,
        "in_proj_weight": property(_int4_smha_in_proj_weight),
        "_init_streaming_state": _int4_smha_init_streaming_state,
    }
    new_cls = type(
        f"Int4{base_cls.__name__}",
        (base_cls,),
        cls_dict,
    )
    _int4_smha_cls_cache[base_cls] = new_cls
    return new_cls


def _smha_install_int4(
    smha: nn.Module,
    *,
    in_features: int,
    out_features: int,
    group_size: int,
    device: torch.device | str | None,
    dequant_dtype: torch.dtype,
    arena: "Int4Arena | None" = None,
) -> None:
    """Mutate an SMHA instance in place: drop in_proj_weight Parameter,
    register packed/scale buffers, hot-swap class to the int4 subclass.

    After this returns, ``smha.in_proj_weight`` returns a freshly-
    dequanted bf16 tensor on every read, and the original bf16
    Parameter has been freed.

    If ``arena`` is supplied, packed/scale buffers are carved out of
    the shared arena instead of allocated per-module. See
    :class:`Int4Arena` for the rationale on Jetson Orin.
    """
    base_cls = type(smha)
    int4_cls = _get_int4_smha_subclass(base_cls)

    # Drop the bf16 Parameter slot.
    if "in_proj_weight" in smha._parameters:
        del smha._parameters["in_proj_weight"]
    # Defensive: also clear it from __dict__ if some path stashed it there.
    if "in_proj_weight" in smha.__dict__:
        del smha.__dict__["in_proj_weight"]

    # Compute packed shapes — must match the offline quantizer.
    pad_in = (-in_features) % 2
    in_padded = in_features + pad_in
    n_groups = (in_padded + group_size - 1) // group_size

    # Allocate empty packed/scale buffers on the target device. Filled
    # later by the stream loader. Carve from the shared arena on the
    # Jetson Orin path; fall back to per-module ``torch.empty`` on the
    # CPU unit-test path.
    if arena is not None:
        packed = arena.alloc_packed((out_features, in_padded // 2))
        scale = arena.alloc_scale((out_features, n_groups))
    else:
        packed = torch.empty(
            (out_features, in_padded // 2),
            dtype=torch.uint8,
            device=device,
        )
        scale = torch.empty(
            (out_features, n_groups),
            dtype=torch.float16,
            device=device,
        )
    smha.register_buffer("_in_proj_packed", packed)
    smha.register_buffer("_in_proj_scale", scale)

    # Stash shape metadata so the property doesn't have to recompute.
    smha._in_proj_in_features = int(in_features)
    smha._in_proj_out_features = int(out_features)
    smha._in_proj_group_size = int(group_size)
    smha._in_proj_in_padded = int(in_padded)
    smha._in_proj_n_groups = int(n_groups)
    smha._in_proj_dequant_dtype = dequant_dtype

    # Promote the instance to the int4 subclass. Must come after the
    # _parameters delete so the property fully shadows lookups.
    smha.__class__ = int4_cls


def swap_smha_to_int4(
    root: nn.Module,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    group_size: int = GROUP_SIZE,
    arena: "Int4Arena | None" = None,
) -> list[str]:
    """Walk ``root`` and class-promote every SMHA to the int4 variant.

    Reads the original ``in_proj_weight.shape`` (which is fine on a meta
    skeleton — meta tensors carry shape but no storage), then deletes
    the bf16 Parameter, allocates packed buffers on ``device``, and
    flips ``__class__`` to the int4 subclass.

    If ``arena`` is supplied, packed/scale buffers are carved out of
    the shared arena instead of allocated per-module. The caller is
    responsible for sizing the arena via :func:`plan_int4_arena` to
    include the SMHA contribution — typically the same arena is passed
    to :func:`swap_linears_to_int4` and :func:`swap_smha_to_int4` in
    sequence so everything lives in a single contiguous pool.

    Returns the fully-qualified names of every SMHA that was swapped.
    """
    try:
        from moshi.modules.transformer import StreamingMultiheadAttention
    except ImportError as e:
        raise ImportError(
            "swap_smha_to_int4: cannot import moshi.modules.transformer.StreamingMultiheadAttention"
        ) from e

    swapped: list[str] = []

    for full_name, m in root.named_modules():
        if not isinstance(m, StreamingMultiheadAttention):
            continue
        # Skip already-int4ed (idempotent).
        if hasattr(m, "_in_proj_packed"):
            swapped.append(full_name)
            continue
        # in_proj_weight may live as a Parameter or as an attribute that
        # was set later — check both. On a fresh meta-init it's a
        # Parameter in m._parameters.
        w = m._parameters.get("in_proj_weight", None)
        if w is None:
            w = getattr(m, "in_proj_weight", None)
        if w is None:
            # Some SMHA instances are constructed with skip_self_attn or
            # similar — nothing to pack.
            continue
        out_features, in_features = int(w.shape[0]), int(w.shape[1])
        _smha_install_int4(
            m,
            in_features=in_features,
            out_features=out_features,
            group_size=group_size,
            device=device,
            dequant_dtype=dtype,
            arena=arena,
        )
        swapped.append(full_name)
    return swapped


def smha_copy_packed_in_proj_(
    smha: nn.Module,
    packed: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    """Copy packed in_proj_weight buffers into an int4-promoted SMHA.

    Used by the stream loader. Mirrors ``Int4Linear.copy_packed_``.
    """
    if not hasattr(smha, "_in_proj_packed"):
        raise TypeError(
            f"smha_copy_packed_in_proj_: {type(smha).__name__} has no "
            f"_in_proj_packed buffer; was swap_smha_to_int4 called?"
        )
    assert packed.shape == smha._in_proj_packed.shape, (
        f"smha_copy_packed_in_proj_: packed shape {tuple(packed.shape)} "
        f"!= buffer shape {tuple(smha._in_proj_packed.shape)}"
    )
    assert scale.shape == smha._in_proj_scale.shape, (
        f"smha_copy_packed_in_proj_: scale shape {tuple(scale.shape)} "
        f"!= buffer shape {tuple(smha._in_proj_scale.shape)}"
    )
    smha._in_proj_packed.copy_(packed.to(smha._in_proj_packed.dtype))
    smha._in_proj_scale.copy_(scale.to(smha._in_proj_scale.dtype))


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

        def key_remap(k: str) -> str:
            return k

    # Build lookups for the module tree.
    #
    # * int4_modules:    name -> Int4Linear instance        (Linear.weight path)
    # * int4_smhas:      name -> SMHA instance with packed in_proj_weight buffers
    # * sd:              state_dict slot name -> Tensor     (kept-bf16 path)
    int4_modules: dict[str, Int4Linear] = {}
    int4_smhas: dict[str, nn.Module] = {}
    for mname, m in module.named_modules():
        if isinstance(m, Int4Linear):
            int4_modules[mname] = m
        elif hasattr(m, "_in_proj_packed"):
            # An SMHA that's been class-promoted by ``swap_smha_to_int4``.
            # We don't isinstance-check ``StreamingMultiheadAttention`` here
            # because that would force a moshi import; the duck-type check
            # on ``_in_proj_packed`` is sufficient and lets the loader stay
            # importable in CPU-only test envs.
            int4_smhas[mname] = m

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
            "num_packed_smha": 0,
            "num_kept": 0,
            "missing_packed": [],
            "missing_kept": [],
            "unexpected_keys": [],
            "group": group,
        }

        # -- Packed tensors → Int4Linear / SMHA buffers ----------------------
        #
        # A packed key can take one of two shapes:
        #
        #   <module>.weight             -> Int4Linear at <module>
        #   <module>.in_proj_weight     -> int4-promoted SMHA at <module>
        #
        # Anything else is a hard error (the offline quantizer should never
        # produce a packed key in any other shape).
        for orig_key in packed_keys:
            remapped = key_remap(orig_key)

            if remapped.endswith(".in_proj_weight"):
                mod_name = remapped[: -len(".in_proj_weight")]
                smha = int4_smhas.get(mod_name)
                if smha is None:
                    msg = (
                        f"stream_load_int4_state_dict: no int4-promoted SMHA at "
                        f"{mod_name!r} (from packed in_proj key {orig_key!r}). "
                        f"Was swap_smha_to_int4(...) called before the loader?"
                    )
                    if strict_packed:
                        raise KeyError(msg)
                    stats["missing_packed"].append(mod_name)
                    continue
                packed = f.get_tensor(f"{orig_key}.q")
                scale = f.get_tensor(f"{orig_key}.scale")
                smha_copy_packed_in_proj_(smha, packed, scale)
                stats["num_packed_smha"] += 1
                if verbose:
                    print(f"  [int4 smha] {mod_name}: {tuple(packed.shape)} u8 + {tuple(scale.shape)} f16")
                continue

            if not remapped.endswith(".weight"):
                raise ValueError(
                    f"packed key {orig_key!r} (remapped {remapped!r}) is neither a '.weight' nor an '.in_proj_weight'"
                )
            mod_name = remapped[: -len(".weight")]
            target = int4_modules.get(mod_name)
            if target is None:
                msg = f"stream_load_int4_state_dict: no Int4Linear at {mod_name!r} (from packed key {orig_key!r})"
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
                print(f"  [int4] {mod_name}: {tuple(packed.shape)} u8 + {tuple(scale.shape)} f16")

        # -- Kept bf16 tensors → module state_dict ---------------------------
        for orig_key in kept_keys:
            remapped = key_remap(orig_key)
            t = f.get_tensor(orig_key)
            if remapped not in sd:
                if strict_kept:
                    raise KeyError(
                        f"stream_load_int4_state_dict: kept key {orig_key!r} (remapped {remapped!r}) not in state_dict"
                    )
                stats["missing_kept"].append(remapped)
                continue
            sd[remapped].copy_(t.to(sd[remapped].dtype))
            stats["num_kept"] += 1

    if verbose:
        print(
            f"  packed_linear={stats['num_packed']} "
            f"packed_smha={stats['num_packed_smha']} "
            f"kept={stats['num_kept']} "
            f"missing_packed={len(stats['missing_packed'])} "
            f"missing_kept={len(stats['missing_kept'])}"
        )

    return stats


__all__ = [
    "QUANT_FORMAT",
    "GROUP_SIZE",
    "Int4Arena",
    "plan_int4_arena",
    "Int4Linear",
    "swap_linears_to_int4",
    "swap_smha_to_int4",
    "smha_copy_packed_in_proj_",
    "stream_load_int4_state_dict",
    "read_int4_metadata",
    "is_int4_checkpoint",
]
