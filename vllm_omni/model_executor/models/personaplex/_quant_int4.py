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


# Chunked design note. Early versions of this arena tried to back the
# packed weights with a single ``torch.empty(packed_bytes, ...)`` call
# (~3.94 GB on PersonaPlex). On the Jetson Orin Nano's forked PyTorch
# build, a single-tensor request that large trips an
# ``NVML_SUCCESS == r INTERNAL ASSERT FAILED`` inside the CUDA caching
# allocator — Tegra's NVML surface doesn't expose the device-memory
# queries that the giant-block growth path relies on. A direct
# ``torch.empty`` probe on this box shows progressive single allocs up
# to ~3 GB work reliably; beyond that the allocator intermittently
# fails even with enough free memory on paper.
#
# The arena therefore pre-allocates the packed region as a **list of
# slabs** (default 512 MiB each) and bump-allocates across slabs. Each
# individual slab is well under the NVML-trip threshold. Int4Linear
# buffers that fit entirely inside a single slab remain contiguous via
# ``narrow``+``view``, which is all of them on PersonaPlex (the largest
# individual packed tensor is ~16 MB). The total count of discrete CUDA
# allocations still drops from ~1,100 to ~9 (8 packed slabs + 1 scale
# tensor) — the metric that matters for nvmap pool fragmentation.
_DEFAULT_SLAB_BYTES = 512 * 1024 * 1024  # 512 MiB


class Int4Arena:
    """Slab-backed allocation pool for Int4Linear / int4-SMHA buffers.

    Holds the packed region as a list of uint8 slabs (each at most
    ``slab_bytes``) plus a single ``scale_dtype`` tensor for per-group
    scales, and hands out ``narrow``+``view`` slices via
    :meth:`alloc_packed` and :meth:`alloc_scale`.

    Sizing is caller-responsibility: use :func:`plan_int4_arena` to
    compute the required ``packed_bytes`` and ``scale_elems`` for a
    given module tree before constructing the arena.

    The arena itself knows nothing about Int4Linear or SMHA; it's just
    a bump allocator over a slab list. All the shape-matching lives in
    the callers.

    Notes
    -----
    * The packed region is split into slabs of ``slab_bytes`` bytes
      (default 512 MiB) to stay under the Jetson Orin Nano's ~3 GB
      single-allocation ceiling in the NVML path of the forked PyTorch
      caching allocator. Each individual packed buffer must still fit
      inside a single slab (asserted at ``alloc_packed`` time); on
      PersonaPlex the largest individual packed tensor is ~16 MB so
      this is never a concern. When a buffer would straddle a slab
      boundary, the arena rolls forward to the next slab and leaves
      the tail of the previous one unused — the upper bound on wasted
      space is ``(n_slabs - 1) * max_buffer_size``, negligible in
      practice.
    * ``alloc_packed`` and ``alloc_scale`` raise ``RuntimeError`` if
      the allocation would exceed the arena's capacity.
    * The returned tensors share storage with the backing slabs.
      Freeing them doesn't free arena memory — the whole arena is
      released when the ``Int4Arena`` instance (and every sub-view
      registered as a module buffer) goes out of scope.
    """

    def __init__(
        self,
        *,
        device: torch.device | str | None,
        packed_bytes: int,
        scale_elems: int,
        scale_dtype: torch.dtype = torch.bfloat16,
        slab_bytes: int = _DEFAULT_SLAB_BYTES,
        extra_slabs: int = 1,
    ):
        self.device = torch.device(device) if device is not None else None
        self.scale_dtype = scale_dtype
        self._slab_bytes = int(slab_bytes)
        self._packed_capacity = int(packed_bytes)
        self._scale_capacity = int(scale_elems)

        # Allocate packed slabs. We round capacity up to the next slab
        # boundary plus ``extra_slabs`` extra slabs of padding so the
        # bump allocator is free to "waste" the tail of a slab when a
        # buffer would straddle the boundary without running out of
        # slabs. Default 1 extra slab is a safe bound for arbitrary
        # packed shapes; callers that know their allocations can't
        # straddle (e.g., uniform SMHA packed buffers << slab_bytes,
        # or a single-slab regime where everything fits) can pass
        # ``extra_slabs=0`` to reclaim that padding — important on
        # Jetson Orin where the 0.96 GB SMHA arena cannot afford a
        # second full slab without pushing the total reservation past
        # the remaining CUDA budget.
        base_slabs = (self._packed_capacity + self._slab_bytes - 1) // self._slab_bytes
        n_slabs = max(1, base_slabs + int(extra_slabs))
        self._packed_slabs: list[torch.Tensor] = []
        for _i in range(n_slabs):
            try:
                self._packed_slabs.append(
                    torch.empty(self._slab_bytes, dtype=torch.uint8, device=self.device)
                )
            except Exception as _e:
                try:
                    _free_now = torch.cuda.mem_get_info()[0] / 1e9
                except Exception:
                    _free_now = -1.0
                print(
                    f"    [arena] slab alloc FAIL at i={_i}/{n_slabs} "
                    f"slab_bytes={self._slab_bytes} cuda_free={_free_now:.2f}GB: "
                    f"{type(_e).__name__}: {str(_e)[:200]}",
                    flush=True,
                )
                raise

        # Scale tensor is much smaller (~120 MB on PersonaPlex), well
        # under the single-alloc ceiling, so keep it as one contiguous
        # buffer — adjacent scales then live next to each other at
        # dequant time.
        self._scale = torch.empty(
            self._scale_capacity,
            dtype=scale_dtype,
            device=self.device,
        )

        self._packed_slab_idx = 0  # current slab being bumped into
        self._packed_off = 0  # offset inside current slab
        self._scale_off = 0  # offset inside scale buffer

    def alloc_packed(self, shape: tuple[int, int]) -> torch.Tensor:
        """Carve a ``[out_f, packed_cols]`` uint8 view out of the packed arena.

        Rolls forward to the next slab if the allocation would straddle
        a slab boundary. Each individual buffer must still fit inside a
        single ``slab_bytes``-sized slab.
        """
        out_f, packed_cols = int(shape[0]), int(shape[1])
        n = out_f * packed_cols
        if n > self._slab_bytes:
            raise RuntimeError(
                f"Int4Arena: packed allocation {n} bytes exceeds slab size "
                f"{self._slab_bytes}; increase slab_bytes to accommodate "
                f"the largest individual packed buffer."
            )
        if self._packed_off + n > self._slab_bytes:
            # Roll to next slab; waste the tail of the current one.
            self._packed_slab_idx += 1
            self._packed_off = 0
        if self._packed_slab_idx >= len(self._packed_slabs):
            raise RuntimeError(
                f"Int4Arena: ran out of packed slabs (needed slab index "
                f"{self._packed_slab_idx}, have {len(self._packed_slabs)}). "
                f"plan_int4_arena miscounted or a new module was added after the plan."
            )
        slab = self._packed_slabs[self._packed_slab_idx]
        view = slab.narrow(0, self._packed_off, n).view(out_f, packed_cols)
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
        packed_used = self._packed_slab_idx * self._slab_bytes + self._packed_off
        packed_total = len(self._packed_slabs) * self._slab_bytes
        return {
            "packed_capacity_bytes": packed_total,
            "packed_used_bytes": packed_used,
            "packed_slabs": len(self._packed_slabs),
            "packed_slab_bytes": self._slab_bytes,
            "scale_capacity_elems": self._scale_capacity,
            "scale_used_elems": self._scale_off,
        }


def plan_ring_kv_cache_bytes(
    root: nn.Module,
    *,
    batch_size: int = 1,
    dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Return the total bytes :class:`RingKVCache` will allocate at
    ``streaming_forever`` time across every SMHA in ``root``.

    On entry to streaming mode, moshi's ``StreamingMultiheadAttention``
    (and our int4 subclass) calls ``_init_streaming_state`` per layer,
    which constructs a ``RingKVCache(batch, num_heads, dim_per_head,
    capacity, device, dtype)``. RingKVCache in turn allocates a single
    ``torch.zeros`` backing tensor that holds **both** K and V stacked
    along a leading dim of 2, i.e. shape
    ``[2, batch, num_heads, capacity, dim_per_head]`` in ``dtype``.

    Per-layer bytes are therefore
    ``2 * batch * num_heads * dim_per_head * capacity * itemsize(dtype)``.

    Capacity is read from ``module.context`` if set, else
    ``module.weights_per_step`` (depformer path). If neither is set,
    the module is skipped (would raise at streaming-state-init time).

    Why we need this on the Orin Nano
    ---------------------------------
    On Tegra's forked PyTorch the int4 swap consumes enough cumulative
    caching-allocator pressure that the subsequent per-layer
    ``torch.zeros`` calls at ``streaming_forever`` trip the NVML
    assert. The fix is to include the KV cache budget in the
    ``build_lm_model`` preseed step so the free pool holds enough
    large blocks to serve every layer's KV allocation out of
    already-reserved memory, without ever calling fresh ``cudaMalloc``.

    Safe to call on a meta model — only Python-level attributes are
    read, no tensor allocation happens. Returns ``0`` if moshi is not
    importable (CPU-only unit tests).
    """
    try:
        from moshi.modules.transformer import StreamingMultiheadAttention
    except ImportError:
        return 0

    itemsize = torch.empty((), dtype=dtype).element_size()
    total = 0
    for _name, m in root.named_modules():
        if not isinstance(m, StreamingMultiheadAttention):
            continue
        capacity = getattr(m, "context", None)
        if capacity is None:
            capacity = getattr(m, "weights_per_step", None)
        if not capacity:
            continue
        num_heads = int(getattr(m, "num_heads", 0))
        embed_dim = int(getattr(m, "embed_dim", 0))
        if num_heads <= 0 or embed_dim <= 0:
            continue
        dim_per_head = embed_dim // num_heads
        # K and V share a single [2, B, H, T, D] backing allocation.
        total += 2 * int(batch_size) * num_heads * dim_per_head * int(capacity) * itemsize
    return total


def plan_int4_arena_smha(
    root: nn.Module,
    *,
    group_size: int = GROUP_SIZE,
) -> tuple[int, int]:
    """Return ``(packed_bytes, scale_elems)`` for just the SMHA contribution.

    Walks the meta tree and sums the packed/scale footprint that
    :func:`swap_smha_to_int4` alone would allocate. Useful when the
    caller wants a dedicated arena for SMHA buffers only (because the
    Linear swap already used per-module allocations and the remaining
    SMHA allocations need to live in a single contiguous block to
    avoid tripping Tegra's NVML caching-allocator path).

    Safe to call on ``meta`` tensors. If moshi isn't importable,
    returns ``(0, 0)`` — on CPU-only test environments there are no
    SMHAs to size.
    """
    try:
        from moshi.modules.transformer import StreamingMultiheadAttention
    except ImportError:
        return 0, 0

    packed_bytes = 0
    scale_elems = 0
    for _name, m in root.named_modules():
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


def plan_int4_dequant_scratch_bytes(
    root: nn.Module,
    *,
    should_quantize: Callable[[str, nn.Linear], bool] | None = None,
    group_size: int = GROUP_SIZE,
    dequant_dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Return the total byte size of the :class:`Int4DequantScratch`
    that :func:`attach_int4_dequant_scratch` will allocate for ``root``.

    Mirrors the byte-accounting inside :class:`Int4DequantScratch` — a
    bf16 weight buffer sized for the largest
    ``out_features * in_padded_group`` product, plus a uint8 nibble
    scratch sized for the largest packed tensor, plus a bf16
    scale-cast scratch sized for the largest scale tensor. Safe to
    call on a meta skeleton BEFORE the swap passes.

    Returns ``0`` if nothing in the tree would be quantized.
    """
    if should_quantize is None:
        should_quantize = _default_should_quantize

    max_weight_product = 0
    max_packed_elems = 0
    max_scale_elems = 0

    def _bump(out_f: int, in_f: int) -> None:
        nonlocal max_weight_product, max_packed_elems, max_scale_elems
        pad_in = (-in_f) % 2
        in_padded = in_f + pad_in
        n_groups = (in_padded + group_size - 1) // group_size
        in_padded_group = n_groups * group_size
        prod = out_f * in_padded_group
        if prod > max_weight_product:
            max_weight_product = prod
        packed_elems = out_f * (in_padded // 2)
        if packed_elems > max_packed_elems:
            max_packed_elems = packed_elems
        scale_elems = out_f * n_groups
        if scale_elems > max_scale_elems:
            max_scale_elems = scale_elems

    # Linear pass.
    for name, m in root.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        if not should_quantize(name, m):
            continue
        _bump(int(m.out_features), int(m.in_features))

    # SMHA pass (moshi only).
    try:
        from moshi.modules.transformer import StreamingMultiheadAttention
    except ImportError:
        pass
    else:
        for _name, m in root.named_modules():
            if not isinstance(m, StreamingMultiheadAttention):
                continue
            w = m._parameters.get("in_proj_weight", None)
            if w is None:
                w = getattr(m, "in_proj_weight", None)
            if w is None:
                continue
            _bump(int(w.shape[0]), int(w.shape[1]))

    itemsize = torch.empty((), dtype=dequant_dtype).element_size()
    weight_bytes = max_weight_product * itemsize
    nibble_bytes = max_packed_elems  # uint8 => 1 byte per element
    scale_cast_bytes = max_scale_elems * itemsize
    return weight_bytes + nibble_bytes + scale_cast_bytes


def plan_int4_arena(
    root: nn.Module,
    *,
    should_quantize: Callable[[str, nn.Linear], bool] | None = None,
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


# -- Kept-bf16 arena ---------------------------------------------------------
#
# Background. Even after the int4 swap rewrites ~90 % of the LMModel's
# weights to packed uint8 + fp16 scales, ~830 MB of float tensors survive
# un-quantized: the text embedding (~260 MB), the depformer per-codebook
# embeddings (~8 × 33 MB), the text output head (~260 MB), the
# depformer output heads (``linears.*``), all LayerNorm weights, rotary
# caches, and the bias slots on ``text_linear`` / ``out_norm``.
#
# On a CUDA-with-caching-allocator build these materialize fine as
# per-module ``torch.empty`` calls at the end of ``build_lm_model``. On
# the Jetson Orin Nano, the ~1,100 preceding small int4 swap allocations
# fragment the nvmap sysmem page pool enough that the subsequent
# ~260 MB single-tensor alloc for the text embedding OOMs with ~1.4 GB
# nominally free. This was the original symptom that drove the
# :class:`Int4Arena` work.
#
# The :class:`Int4Arena` approach was to swap ALL int4 buffers into two
# giant contiguous tensors so fragmentation never happens. That
# fundamentally works, but Tegra's forked PyTorch caching allocator
# trips an intermittent ``NVML_SUCCESS == r INTERNAL ASSERT FAILED``
# inside the giant-block growth path when cumulative caching-allocator
# pressure climbs past ~3 GB. Slab-chunking the packed region (down to
# 8 MiB slabs) doesn't fix it because the NVML assertion fires based on
# TOTAL caching state, not any individual allocation.
#
# KeptBf16Arena flips the fix. Instead of arena-ing the int4 buffers
# (where the allocation volume is the fight), we pre-allocate the small
# kept-bf16 footprint (~830 MB) BEFORE the int4 swap runs, while the
# nvmap pool is still clean and contiguous. The int4 swap then falls
# back to its original per-module path, which has been verified to
# reliably land ~4 GB of small allocations on the Orin without tripping
# NVML — the only thing that failed in the baseline was the single big
# ``emb.weight`` alloc at the end, which we now own up front.
#
# Measured capacity on a fresh boot:
#
#     post LMModel(meta) + VllmConfig:  cuda_free ≈ 4.16 GB
#     post KeptBf16Arena alloc:         cuda_free ≈ 3.30 GB   (-0.83 GB)
#     post swap_linears_to_int4:        cuda_free ≈ 1.20 GB
#     post swap_smha_to_int4:           cuda_free ≈ 0.30 GB
#     stream-load completes:            cuda_free ≈ 0.25 GB
#
# The final 0.25 GB headroom is enough for the runtime KV caches and
# activation scratch on PersonaPlex, which peak around 60 MB during the
# 25 Hz Mimi inference loop.


class KeptBf16Arena:
    """Contiguous pre-allocation pool for non-quantized float tensors.

    Owns two backing tensors:

    * ``_float`` — one ``torch.empty(float_bytes, dtype=uint8)`` buffer
      sized to hold every float/complex kept tensor, viewed as ``dtype``
      when carved into sub-slices. Stored as uint8 so we can sub-byte
      address it cleanly.
    * ``_bool`` — (optional) a small ``torch.empty(bool_bytes, dtype=uint8)``
      buffer for the handful of bool-mask tensors that some moshi paths
      register. These are rarely more than a few hundred bytes total.

    Hands out ``narrow``+``view`` slices via :meth:`alloc`, taking the
    target ``shape`` and ``dtype`` so callers don't have to do the byte
    arithmetic themselves.

    Sizing is caller-responsibility: use :func:`plan_kept_bf16_arena`
    to compute ``float_bytes`` by walking the meta model before the
    int4 swap runs.
    """

    def __init__(
        self,
        *,
        device: torch.device | str | None,
        float_bytes: int,
    ):
        self.device = torch.device(device) if device is not None else None
        self._float_capacity = int(float_bytes)
        # Single contiguous uint8 backing tensor. We don't slab-chunk
        # here because the float kept footprint on PersonaPlex is
        # ~830 MB, well under the Tegra NVML trip threshold for a
        # SINGLE torch.empty call on a fresh caching state (measured:
        # up to ~3 GB works reliably). The NVML assertion fires on
        # cumulative allocator pressure, not individual alloc size —
        # which is exactly why we allocate this up front.
        self._float = torch.empty(
            self._float_capacity,
            dtype=torch.uint8,
            device=self.device,
        )
        self._float_off = 0

    def alloc(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """Carve a ``shape``-typed-as-``dtype`` view out of the float arena.

        Returns a view that shares storage with the backing arena.
        Raises ``RuntimeError`` if the allocation would exceed capacity.
        """
        itemsize = torch.empty((), dtype=dtype).element_size()
        n_elems = 1
        for s in shape:
            n_elems *= int(s)
        n_bytes = n_elems * itemsize
        # Align the starting offset to ``itemsize`` so the ``.view(dtype)``
        # cast below is legal (torch requires dtype-aligned storage
        # offsets for cross-dtype views).
        pad = (-self._float_off) % itemsize
        self._float_off += pad
        if self._float_off + n_bytes > self._float_capacity:
            raise RuntimeError(
                f"KeptBf16Arena: allocation of {n_bytes} bytes would exceed "
                f"capacity ({self._float_off + n_bytes} > {self._float_capacity}). "
                f"plan_kept_bf16_arena miscounted or a new kept tensor was "
                f"registered after the plan."
            )
        raw = self._float.narrow(0, self._float_off, n_bytes)
        view = raw.view(dtype).view(*shape)
        self._float_off += n_bytes
        return view

    def stats(self) -> dict[str, int]:
        """Return used / total byte counts for diagnostic logging."""
        return {
            "float_capacity_bytes": self._float_capacity,
            "float_used_bytes": self._float_off,
        }


def _is_to_be_swapped_module(
    fqn: str,
    module: nn.Module,
    should_quantize: Callable[[str, nn.Linear], bool],
) -> bool:
    """Return True if ``module``'s direct tensors will be replaced by
    the int4 swap (so they should NOT be pre-materialized into the
    kept-bf16 arena).

    Matches:
      * ``nn.Linear`` instances where ``should_quantize(fqn, m)`` is True
        (``swap_linears_to_int4`` will replace the whole module, dropping
        its ``weight`` and ``bias`` parameters).
      * ``moshi.modules.transformer.StreamingMultiheadAttention``
        instances (``swap_smha_to_int4`` will delete ``in_proj_weight``
        and install ``_in_proj_packed`` / ``_in_proj_scale`` buffers —
        but NOTE that other SMHA tensors like ``out_proj`` weights or
        registered buffers are NOT touched; those live on SMHA's child
        modules and get handled as normal kept tensors on the recursive
        walk).

    The SMHA match here only governs the SMHA's own ``_parameters`` /
    ``_buffers`` (where ``in_proj_weight`` lives), not its child
    modules.
    """
    if isinstance(module, nn.Linear) and should_quantize(fqn, module):
        return True
    try:
        from moshi.modules.transformer import StreamingMultiheadAttention
    except ImportError:
        return False
    if isinstance(module, StreamingMultiheadAttention):
        return True
    return False


def _iter_kept_meta_tensors(
    root: nn.Module,
    *,
    should_quantize: Callable[[str, nn.Linear], bool],
):
    """Yield ``(module, attr_kind, attr_name, tensor)`` for every meta
    parameter/buffer that will survive the int4 swap.

    ``attr_kind`` is ``"param"`` or ``"buffer"``.

    Skips:
      * Tensors directly owned by a to-be-swapped Linear (its weight +
        bias — will be replaced by the Int4Linear installer).
      * ``in_proj_weight`` directly on an SMHA (will be replaced by
        packed buffers). Other SMHA-direct tensors are kept.
      * Non-meta tensors (nothing to pre-materialize).
    """
    for fqn, m in root.named_modules():
        swapped = _is_to_be_swapped_module(fqn, m, should_quantize)
        is_smha = False
        if swapped and not isinstance(m, nn.Linear):
            # _is_to_be_swapped_module returned True for something
            # non-Linear; the only other match is SMHA.
            is_smha = True

        for p_name, p in list(m._parameters.items()):
            if p is None:
                continue
            if p.device.type != "meta":
                continue
            if swapped and isinstance(m, nn.Linear):
                # The entire nn.Linear module will be replaced.
                continue
            if is_smha and p_name == "in_proj_weight":
                continue
            yield m, "param", p_name, p

        for b_name, b in list(m._buffers.items()):
            if b is None:
                continue
            if b.device.type != "meta":
                continue
            # Linear has no registered buffers by default; SMHA direct
            # buffers (rotary caches, etc.) survive the swap and are
            # kept.
            yield m, "buffer", b_name, b


def plan_kept_bf16_arena(
    root: nn.Module,
    *,
    dtype: torch.dtype = torch.bfloat16,
    should_quantize: Callable[[str, nn.Linear], bool] | None = None,
) -> int:
    """Return ``float_bytes`` needed by a :class:`KeptBf16Arena` for ``root``.

    Walks the meta module tree once and sums the byte footprint of every
    float / complex kept tensor (post-``model.to(dtype)`` cast). Int /
    bool kept tensors are excluded — they stay per-module at
    materialization time since they're tiny (<1 MB total on
    PersonaPlex) and don't contribute to fragmentation.

    ``dtype`` is the final float dtype the model will be cast to; it
    sizes the arena under the assumption that ``model.to(dtype=dtype)``
    will eventually run (which :func:`_moshi.build_lm_model` does after
    the swap).
    """
    if should_quantize is None:
        should_quantize = _default_should_quantize

    itemsize = torch.empty((), dtype=dtype).element_size()
    total = 0
    alignment_slack = 0
    for _m, _kind, _name, t in _iter_kept_meta_tensors(
        root, should_quantize=should_quantize
    ):
        if not (t.is_floating_point() or t.is_complex()):
            continue
        n_elems = 1
        for s in t.shape:
            n_elems *= int(s)
        total += n_elems * itemsize
        # Each allocation may require up to ``itemsize - 1`` bytes of
        # leading padding for dtype alignment. Overhead is negligible
        # but count it to keep the plan a strict upper bound.
        alignment_slack += itemsize - 1
    return total + alignment_slack


def pre_materialize_kept_bf16(
    root: nn.Module,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    should_quantize: Callable[[str, nn.Linear], bool] | None = None,
) -> KeptBf16Arena:
    """Allocate a :class:`KeptBf16Arena` and in-place replace every meta
    float kept tensor in ``root`` with a view into that arena.

    Run this BEFORE :func:`swap_linears_to_int4` and
    :func:`swap_smha_to_int4` so the single big arena allocation lands
    while the CUDA free pool is still clean. After this call, the int4
    swap can use its per-module ``torch.empty`` path without worrying
    about fragmenting the kept-tensor allocation path — the kept
    tensors already have storage.

    Returns the arena so callers can introspect ``arena.stats()`` for
    diagnostic logging or hold onto the reference to keep the backing
    storage alive. (The arena is also implicitly kept alive by every
    view registered as a module buffer / parameter, so dropping the
    return value is safe in production paths.)

    Non-float kept tensors (ints, bools) are left at ``meta`` for the
    caller's existing per-module meta walk to materialize. They're
    tiny and don't drive fragmentation.
    """
    if should_quantize is None:
        should_quantize = _default_should_quantize

    float_bytes = plan_kept_bf16_arena(
        root, dtype=dtype, should_quantize=should_quantize
    )
    arena = KeptBf16Arena(device=device, float_bytes=float_bytes)

    for m, kind, name, t in _iter_kept_meta_tensors(
        root, should_quantize=should_quantize
    ):
        if not (t.is_floating_point() or t.is_complex()):
            continue
        # The meta tensor's dtype may be float32 (if the module was
        # constructed without a dtype kwarg, which is the case for
        # ``text_linear`` / ``out_norm`` in LMModel), but we allocate
        # at the final cast dtype so ``model.to(dtype=dtype)`` below
        # is a no-op on these views instead of creating fresh
        # standalone tensors.
        view = arena.alloc(tuple(t.shape), dtype)
        if kind == "param":
            m._parameters[name] = torch.nn.Parameter(
                view, requires_grad=t.requires_grad
            )
        else:
            m._buffers[name] = view

    return arena


# -- Int4DequantScratch ------------------------------------------------------
#
# Background. The naive ``Int4Linear._dequant_weight`` /
# ``_int4_smha_in_proj_weight`` paths allocate five fresh tensors per
# call: ``lo`` + ``hi`` (uint8 nibble masks), ``unp`` (int8 full-width
# buffer), ``q`` (bf16 cast of ``unp`` then ``- 8.0``), and ``w``
# (``q * scale`` reshape). For the largest PersonaPlex SMHA
# (out=12288, in=4096) the peak transient footprint during a single
# dequant is ~1.1 GB of bf16/int8/uint8 tensors.
#
# On a discrete GPU with gigabytes of headroom this is fine — the
# caching allocator reuses the same freed blocks for every module, so
# only one module's worth of transient is live at a time. On the
# Jetson Orin Nano 8 GB budget, post-load we have ~0.5 GB free, which
# isn't enough room for even ONE SMHA's worth of transient bf16 —
# the second forward (first real transformer pass after the warmup
# frame) trips Tegra's NVML assert inside ``(packed >> 4) & 0x0F``.
#
# Fix. Pre-allocate a single bf16 scratch buffer once, sized for the
# largest Int4Linear / Int4SMHA module in the model, and carve a
# view out of it on each dequant call. Write the unpacked nibbles
# directly into the scratch via ``copy_`` (which handles the
# uint8→bf16 conversion in a single cudaMemcpy without creating a
# bf16 temporary), then ``sub_(8.0)`` and ``mul_(scale)`` in-place.
#
# Peak transient per dequant is now the scratch view (free, already
# reserved) plus two small uint8 temporaries for ``packed & 0x0F``
# and ``packed >> 4`` (~50 MB total for the largest SMHA), plus the
# ``scale.to(bf16)`` tiny temporary (~1 MB). Total transient ~55 MB
# vs ~1.1 GB in the naive path.
#
# Safety. The returned tensor is a VIEW of the shared scratch. This
# means two live dequanted weights cannot coexist — as soon as the
# next dequant call lands, the previous view's contents are
# clobbered. Moshi's transformer consumes each dequanted weight
# synchronously in a single ``F.linear`` / ``multi_linear`` call
# before the next ``in_proj_weight`` / ``linear.weight`` access, and
# within a single CUDA stream the two op enqueue orders are
# guaranteed serialized, so the reuse is safe. This property would
# break under CUDA-graph capture (the graph would capture pointers
# into the scratch that get overwritten before replay), which is why
# the Orin Nano deployment path also sets ``NO_CUDA_GRAPH=1`` to
# disable moshi's ``CUDAGraphed`` wrapper.


class Int4DequantScratch:
    """Shared scratch buffer pool for int4 dequant across all modules.

    Owns THREE contiguous buffers sized for the largest module in the
    model. Each dequant call carves views out of them and writes
    directly, eliminating every transient torch.empty in the hot path:

    * ``_flat`` (bf16) — sized ``max_out_f * max_in_padded_group``.
      Holds the dequanted weight view that the caller receives. This
      is the biggest buffer (~185 MB for PersonaPlex).
    * ``_uint8_nibble`` (uint8) — sized ``max_packed_elems``. Holds
      the nibble-mask intermediate for ``packed & 0x0F`` and
      ``packed >> 4``. Without it, each dequant would allocate a
      fresh 44 MB uint8 temporary per nibble, which on the Orin
      Nano's post-load ~0.5 GB free budget trips Tegra's NVML assert
      on the second forward pass. ~44 MB.
    * ``_scale_cast`` (bf16) — sized ``max_scale_elems``. Holds the
      scale tensor cast from fp16 → bf16 (the dequant math casts
      through the compute dtype). Tiny (~1 MB) but still better to
      preseed it than pay a fresh torch.empty per call.
    """

    def __init__(
        self,
        *,
        max_out_f: int,
        max_in_padded_group: int,
        max_packed_elems: int,
        max_scale_elems: int,
        device: torch.device | str,
        dequant_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.max_out_f = int(max_out_f)
        self.max_in_padded_group = int(max_in_padded_group)
        self.max_packed_elems = int(max_packed_elems)
        self.max_scale_elems = int(max_scale_elems)
        self.device = device
        self.dequant_dtype = dequant_dtype
        itemsize = torch.empty((), dtype=dequant_dtype).element_size()
        # bf16 dequanted-weight buffer (the big one).
        self._weight_bytes = self.max_out_f * self.max_in_padded_group * itemsize
        self._weight_byte_buf = torch.empty(
            self._weight_bytes, dtype=torch.uint8, device=device
        )
        self._flat = self._weight_byte_buf.view(dequant_dtype)
        # Nibble-mask uint8 scratch. Sized for the largest packed
        # tensor in the model.
        self._uint8_nibble = torch.empty(
            self.max_packed_elems, dtype=torch.uint8, device=device
        )
        # Scale cast buffer. Sized for the largest scale tensor.
        self._scale_cast = torch.empty(
            self.max_scale_elems, dtype=dequant_dtype, device=device
        )
        self._nibble_bytes = self._uint8_nibble.numel() * 1
        self._scale_cast_bytes = self._scale_cast.numel() * itemsize

    def weight_view(self, out_f: int, in_padded_group: int) -> torch.Tensor:
        """Return a fresh ``[out_f, in_padded_group]`` bf16 view of the weight scratch."""
        need = int(out_f) * int(in_padded_group)
        if need > self._flat.numel():
            raise RuntimeError(
                f"Int4DequantScratch: weight request {out_f}x{in_padded_group} "
                f"({need} elems) exceeds scratch capacity {self._flat.numel()}"
            )
        return self._flat.narrow(0, 0, need).view(out_f, in_padded_group)

    def nibble_view_like(self, packed: torch.Tensor) -> torch.Tensor:
        """Return a uint8 scratch view shaped like ``packed``."""
        need = packed.numel()
        if need > self._uint8_nibble.numel():
            raise RuntimeError(
                f"Int4DequantScratch: nibble request {need} elems exceeds "
                f"scratch capacity {self._uint8_nibble.numel()}"
            )
        return self._uint8_nibble.narrow(0, 0, need).view_as(packed)

    def scale_cast_view(self, out_f: int, n_groups: int) -> torch.Tensor:
        """Return a bf16 scratch view shaped ``[out_f, n_groups]``."""
        need = int(out_f) * int(n_groups)
        if need > self._scale_cast.numel():
            raise RuntimeError(
                f"Int4DequantScratch: scale-cast request {out_f}x{n_groups} "
                f"({need} elems) exceeds scratch capacity {self._scale_cast.numel()}"
            )
        return self._scale_cast.narrow(0, 0, need).view(out_f, n_groups)

    def byte_size(self) -> int:
        return int(self._weight_bytes + self._nibble_bytes + self._scale_cast_bytes)


def _dequant_into_scratch(
    *,
    packed: torch.Tensor,
    scale: torch.Tensor,
    scratch: Int4DequantScratch,
    out_f: int,
    in_features: int,
    in_padded: int,
    n_groups: int,
    group: int,
    dequant_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequant packed int4 into a shared scratch and return a view slice.

    Writes directly into ``scratch``'s backing buffers with ZERO new
    tensor allocations (on CUDA — on CPU the ``copy_`` temporaries
    may still route through allocator bookkeeping). The returned
    tensor is a view of the scratch; the caller must consume it
    before the next dequant call on the same scratch instance.
    """
    in_padded_group = n_groups * group
    w_flat = scratch.weight_view(out_f, in_padded_group)
    if in_padded_group != in_padded:
        # Zero the padding region so ``sub_(8.0)`` + ``mul_(scale)``
        # produces deterministic values there (they're dropped by the
        # final slice, but we want reproducibility under CUDA nondet).
        w_flat[:, in_padded:].zero_()
    w_unp = w_flat[:, :in_padded]
    # Nibble extraction into the pre-allocated uint8 scratch via
    # ``out=``. This avoids the fresh ~44 MB uint8 temporary that
    # ``packed & 0x0F`` would otherwise allocate, which is the last
    # transient that trips NVML on the Orin Nano's fragmented-nvmap
    # post-load budget.
    nibble = scratch.nibble_view_like(packed)
    torch.bitwise_and(packed, 0x0F, out=nibble)
    w_unp[:, 0::2].copy_(nibble)
    torch.bitwise_right_shift(packed, 4, out=nibble)
    w_unp[:, 1::2].copy_(nibble)
    # Shift [0, 15] → [-8, 7]. Applied to the full ``w_flat`` (covering
    # any padded region — pre-zeroed above).
    w_flat.sub_(8.0)
    # Cast the scale tensor into the pre-allocated bf16 scratch via
    # ``copy_`` (converts fp16 → bf16 on the memcpy), then broadcast.
    scale_cast = scratch.scale_cast_view(out_f, n_groups)
    scale_cast.copy_(scale)
    w_grp = w_flat.view(out_f, n_groups, group)
    w_grp.mul_(scale_cast.unsqueeze(-1))
    return w_flat[:, :in_features]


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
        arena: Int4Arena | None = None,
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
        """Return the full [out, in] dequantized weight in ``dequant_dtype``.

        Two code paths:

        * **Shared scratch** (``self._int4_scratch`` is set). Writes
          the dequant directly into the model-wide scratch buffer via
          :func:`_dequant_into_scratch`, producing ~55 MB of transient
          uint8 temporaries total. This is the path the Jetson Orin
          Nano deployment uses; see :class:`Int4DequantScratch`.
        * **Per-call allocation** (fallback). Allocates fresh ``unp``
          / ``q`` / ``w`` tensors on every call. Used by CPU unit
          tests and any caller that hasn't wired up a shared scratch.
        """
        packed = self.packed
        scale = self.scale
        out_f = self.out_features
        n_groups = scale.shape[1]

        scratch: Int4DequantScratch | None = getattr(self, "_int4_scratch", None)
        if scratch is not None:
            return _dequant_into_scratch(
                packed=packed,
                scale=scale,
                scratch=scratch,
                out_f=out_f,
                in_features=self.in_features,
                in_padded=self._in_padded,
                n_groups=n_groups,
                group=self.group_size,
                dequant_dtype=self.dequant_dtype,
            )

        # Fallback (CPU / standalone tests): per-call allocation path.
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
    arena: Int4Arena | None = None,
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

    Uses the shared :class:`Int4DequantScratch` attached to the module
    when present (the Jetson Orin Nano path). Otherwise falls back to
    per-call allocation so CPU-only tests continue to work.
    """
    packed = self._in_proj_packed
    scale = self._in_proj_scale
    out_f = self._in_proj_out_features
    in_features = self._in_proj_in_features
    in_padded = self._in_proj_in_padded
    n_groups = self._in_proj_n_groups
    group = self._in_proj_group_size
    dequant_dtype = self._in_proj_dequant_dtype

    scratch: Int4DequantScratch | None = getattr(self, "_int4_scratch", None)
    if scratch is not None:
        return _dequant_into_scratch(
            packed=packed,
            scale=scale,
            scratch=scratch,
            out_f=out_f,
            in_features=in_features,
            in_padded=in_padded,
            n_groups=n_groups,
            group=group,
            dequant_dtype=dequant_dtype,
        )

    # Fallback (CPU / standalone tests): per-call allocation path.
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
    return w[:, :in_features]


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
    arena: Int4Arena | None = None,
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
    arena: Int4Arena | None = None,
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


def attach_int4_dequant_scratch(
    root: nn.Module,
    *,
    device: torch.device | str,
    dequant_dtype: torch.dtype = torch.bfloat16,
) -> Int4DequantScratch:
    """Allocate one :class:`Int4DequantScratch` sized for the largest module in ``root``.

    Walks every :class:`Int4Linear` and every int4-promoted SMHA under
    ``root``, computes the maximum ``out_features * in_padded_group``
    product across them, allocates a single bf16 scratch buffer of
    that size on ``device``, and stashes a reference under
    ``mod._int4_scratch`` on every matched module. The module's
    ``_dequant_weight`` / ``in_proj_weight`` property then writes into
    the shared scratch instead of calling ``torch.empty`` per dequant,
    dropping peak transient memory from ~1.1 GB to ~55 MB on the
    largest PersonaPlex SMHA — the difference between fitting and OOM
    on the Orin Nano's ~0.5 GB post-load free budget.

    The scratch is also attached as ``root._int4_scratch`` so the
    build driver can track the allocation for memory accounting and
    so the scratch stays live as long as the model does (otherwise
    Python would drop it once this function returns).

    Call AFTER :func:`swap_linears_to_int4` and :func:`swap_smha_to_int4`
    have both run — the function needs the int4 modules to already be
    in place to size the scratch.

    Returns the allocated :class:`Int4DequantScratch` instance.
    """
    max_out_f = 0
    max_in_padded_group = 0
    max_product = 0
    max_packed_elems = 0
    max_scale_elems = 0
    module_count = 0
    int4_mods: list[nn.Module] = []
    for _name, m in root.named_modules():
        if isinstance(m, Int4Linear):
            out_f = int(m.out_features)
            in_padded_group = int(m._in_padded_group)
            packed_elems = int(m.packed.numel())
            scale_elems = int(m.scale.numel())
        elif hasattr(m, "_in_proj_packed"):
            # int4-promoted SMHA.
            out_f = int(m._in_proj_out_features)
            group = int(m._in_proj_group_size)
            n_groups = int(m._in_proj_n_groups)
            in_padded_group = n_groups * group
            packed_elems = int(m._in_proj_packed.numel())
            scale_elems = int(m._in_proj_scale.numel())
        else:
            continue
        int4_mods.append(m)
        module_count += 1
        prod = out_f * in_padded_group
        if prod > max_product:
            max_product = prod
            max_out_f = out_f
            max_in_padded_group = in_padded_group
        if packed_elems > max_packed_elems:
            max_packed_elems = packed_elems
        if scale_elems > max_scale_elems:
            max_scale_elems = scale_elems

    if module_count == 0:
        raise RuntimeError(
            "attach_int4_dequant_scratch: found no Int4Linear / int4 SMHA "
            "modules under root — was swap_*_to_int4 called first?"
        )

    scratch = Int4DequantScratch(
        max_out_f=max_out_f,
        max_in_padded_group=max_in_padded_group,
        max_packed_elems=max_packed_elems,
        max_scale_elems=max_scale_elems,
        device=device,
        dequant_dtype=dequant_dtype,
    )
    for m in int4_mods:
        m._int4_scratch = scratch
    # Keep a reference on the root so Python doesn't drop the scratch.
    root._int4_scratch = scratch
    return scratch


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

    # Always open the safetensors file with ``device="cpu"``. Passing
    # ``device="cuda"`` would have safetensors allocate each tensor
    # directly on the GPU inside ``get_tensor`` — which on the Jetson
    # Orin Nano's Tegra caching allocator floods the nvmap pool with
    # thousands of short-lived allocations (one per packed / scale /
    # kept tensor in the 7B checkpoint) and reliably trips the NVML
    # assert in the allocator's OOM handler, EVEN when the destination
    # buffers are pre-allocated. Opening with ``device="cpu"`` returns
    # host tensors; the subsequent ``.copy_()`` into the device-
    # resident packed / scale / kept buffer is a direct cudaMemcpy
    # with no intermediate CUDA allocation.
    with safe_open(path, framework="pt", device="cpu") as f:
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
    "plan_int4_arena_smha",
    "plan_int4_dequant_scratch_bytes",
    "plan_ring_kv_cache_bytes",
    "KeptBf16Arena",
    "plan_kept_bf16_arena",
    "pre_materialize_kept_bf16",
    "Int4Linear",
    "Int4DequantScratch",
    "swap_linears_to_int4",
    "swap_smha_to_int4",
    "attach_int4_dequant_scratch",
    "smha_copy_packed_in_proj_",
    "stream_load_int4_state_dict",
    "read_int4_metadata",
    "is_int4_checkpoint",
]
