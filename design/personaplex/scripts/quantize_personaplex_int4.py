"""Offline PersonaPlex int4 quantization — main_decoder + Depformer 2-D weights.

Produces a drop-in replacement for ``model.safetensors`` in which every
2-D ``.weight`` tensor in the main Helium transformer + the Depformer has
been packed to **int4 group=128 symmetric** (weights-only). Embeddings
and output heads stay bf16 because quantizing them tends to hurt
vocabulary fidelity at this size.

Output schema (single safetensors file)
----------------------------------------

For each quantized tensor ``<key>`` the output file contains:

    <key>.q     uint8   shape (out_features, ceil(in_features / 2))
                        two 4-bit unsigned values per byte, low nibble first.
                        Raw int4 range is [0, 15]; symmetric zero at 8.
    <key>.scale float16 shape (out_features, ceil(in_features / group))
                        per-(row, in-group) scale. ``group = 128``.
    <key>.inf   int32   shape (2,)  -- (in_features, out_features), so the
                        loader can reconstruct the original 2-D shape
                        without depending on the name → shape mapping.

Every non-quantized tensor (1-D norms, embeddings, output heads, and the
entire mimi codec file if the caller also passes it) is carried through
verbatim at its original dtype.

The file header's ``__metadata__`` dict gets these keys:

    "quant.format"          = "int4_g128_sym_v1"
    "quant.group"           = "128"
    "quant.packed_keys"     = "<key1>,<key2>,..."  (comma-separated)
    "quant.kept_bf16_keys"  = "<key1>,<key2>,..."  (same, for audit)

Compatibility
-------------

The matching runtime loader lives in
``vllm_omni/model_executor/models/personaplex/_quant_int4.py`` (module
``load_int4_state_dict``). It consumes this file and yields real
``Int4Linear`` modules with packed storage. The loader refuses files whose
``quant.format`` metadata doesn't match ``int4_g128_sym_v1``.

Usage
-----

On dgxe::

    source ~/vllm-omni-venv/bin/activate
    cd ~/dev/repos/vllm-omni
    python design/personaplex/scripts/quantize_personaplex_int4.py \\
        ~/.cache/huggingface/hub/models--nvidia--personaplex-7b-v1/snapshots/<sha>/model.safetensors \\
        ~/models/personaplex-7b-v1-int4/model.int4.safetensors

The output file is ~4.0 GB. The script also prints a per-category size
summary and the end-to-end max-absolute dequant error so quality
regressions surface immediately.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


# -- Quant config -------------------------------------------------------------

QUANT_FORMAT = "int4_g128_sym_v1"
GROUP_SIZE = 128


def should_quant(name: str, tensor: torch.Tensor) -> bool:
    """Return True if this tensor should be packed to int4.

    We pack two classes of 2-D weight tensors:

    1. Every ``<module>.weight`` belonging to an ``nn.Linear`` (these
       become :class:`Int4Linear` at runtime), and

    2. Every ``<module>.in_proj_weight`` belonging to a moshi
       ``StreamingMultiheadAttention`` (these are dequantized via the
       ``@property in_proj_weight`` on the int4-promoted SMHA — see
       ``_quant_int4.swap_smha_to_int4`` for the runtime mechanism).

    Both classes have a corresponding runtime hook in
    ``_quant_int4.stream_load_int4_state_dict``. Anything else stays
    bf16:

    - **embeddings** (``emb.``, ``text_emb.``, ``depformer_emb.``,
      ``depformer_text_emb.``) — sparse lookups, quantization hurts
      vocabulary fidelity more than it helps;
    - **output heads** (``text_linear``, ``linears.``) — same reason;
    - any 2-D Parameter that is neither a ``.weight`` nor an
      ``.in_proj_weight``.

    Packing in_proj_weight reclaims ~4.43 GB on PersonaPlex (the
    Helium + Depformer self-attention QKV stacks), which is the
    difference between fitting and not-fitting Orin Nano 8 GB. See
    ``design/personaplex/13-quant-fit-check.md`` for the breakdown.
    """
    if tensor.dim() != 2:
        return False
    tail = name.rsplit(".", 1)[-1] if "." in name else name
    if tail not in ("weight", "in_proj_weight"):
        return False
    # Embeddings — sparse lookups, keep bf16.
    if name.startswith("emb."):
        return False
    if name.startswith("text_emb."):
        return False
    if name.startswith("depformer_emb."):
        return False
    if name.startswith("depformer_text_emb."):
        return False
    # Output heads — logit fidelity, keep bf16.
    if name.startswith("text_linear"):
        return False
    if name.startswith("linears."):  # depformer per-codebook output heads
        return False
    return True


# -- Packing helpers ----------------------------------------------------------


def _pack_int4_rows(weight_fp: torch.Tensor, group: int = GROUP_SIZE):
    """Pack a [out, in] tensor into int4 group-sym quantized form.

    Returns ``(packed_u8, scale_fp16)`` where:
        packed_u8.shape  = (out, ceil(in / 2))
        scale_fp16.shape = (out, ceil(in / group))

    Uses symmetric quant: ``q = round(w / scale) + 8`` clipped to [0, 15],
    where ``scale = max(|w|) / 7`` per (row, group).
    """
    assert weight_fp.dim() == 2
    out_f, in_f = weight_fp.shape
    w = weight_fp.to(torch.float32)

    # Pad in_f to a multiple of ``group`` so we have exact groups per row.
    pad_in = (-in_f) % group
    if pad_in:
        w = torch.nn.functional.pad(w, (0, pad_in))
    in_f_padded = in_f + pad_in
    n_groups = in_f_padded // group

    # Per-(row, group) max-abs for symmetric scale.
    w_grouped = w.reshape(out_f, n_groups, group)
    absmax = w_grouped.abs().amax(dim=-1)                # [out, n_groups]
    scale = (absmax / 7.0).clamp_min(1e-8)               # avoid zero-scale
    # Quantize.
    q = torch.round(w_grouped / scale.unsqueeze(-1)).clamp(-8, 7).to(torch.int8)
    # Shift to unsigned [0, 15].
    q_u8 = (q + 8).to(torch.uint8).reshape(out_f, in_f_padded)

    # Pack two nibbles per byte, low nibble first.
    if in_f_padded % 2:
        q_u8 = torch.nn.functional.pad(q_u8, (0, 1))  # shouldn't happen w/ group=128
    lo = q_u8[:, 0::2]
    hi = q_u8[:, 1::2]
    packed = (lo | (hi << 4)).contiguous()             # uint8 [out, in_f_padded/2]

    return packed, scale.to(torch.float16)


def _dequant_int4_rows(
    packed: torch.Tensor, scale: torch.Tensor, in_features: int, group: int = GROUP_SIZE
) -> torch.Tensor:
    """Inverse of ``_pack_int4_rows``. Returns a [out, in_features] float32."""
    out_f = packed.shape[0]
    # Unpack two nibbles per byte.
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    # Interleave back into [out, 2 * packed_cols]
    unp = torch.empty((out_f, packed.shape[1] * 2), dtype=torch.int16, device=packed.device)
    unp[:, 0::2] = lo.to(torch.int16)
    unp[:, 1::2] = hi.to(torch.int16)
    # Back to signed [-8, 7].
    q = unp.to(torch.float32) - 8.0
    # Expand scale across its group.
    n_groups = scale.shape[1]
    in_f_padded = n_groups * group
    q = q[:, :in_f_padded].reshape(out_f, n_groups, group)
    w = q * scale.to(torch.float32).unsqueeze(-1)
    w = w.reshape(out_f, in_f_padded)[:, :in_features]
    return w


# -- Main ---------------------------------------------------------------------


def quantize_file(in_path: Path, out_path: Path, *, verbose: bool = True) -> dict:
    assert in_path.is_file(), f"input not found: {in_path}"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    packed_keys: list[str] = []
    kept_keys: list[str] = []
    out_tensors: dict[str, torch.Tensor] = {}

    bytes_in = 0
    bytes_out_quant = 0
    bytes_out_kept = 0
    max_dequant_err = 0.0

    t0 = time.time()
    with safe_open(str(in_path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        n = len(keys)
        for i, key in enumerate(keys):
            t = f.get_tensor(key)
            bytes_in += t.numel() * t.element_size()

            if should_quant(key, t):
                packed, scale = _pack_int4_rows(t, group=GROUP_SIZE)
                # Quality sniff: dequant and max-abs error (float32 vs original).
                deq = _dequant_int4_rows(packed, scale, in_features=t.shape[1], group=GROUP_SIZE)
                err = (t.to(torch.float32) - deq).abs().max().item()
                if err > max_dequant_err:
                    max_dequant_err = err

                out_tensors[f"{key}.q"] = packed
                out_tensors[f"{key}.scale"] = scale
                out_tensors[f"{key}.inf"] = torch.tensor(
                    [t.shape[1], t.shape[0]], dtype=torch.int32
                )
                packed_keys.append(key)
                bytes_out_quant += (
                    packed.numel() * packed.element_size()
                    + scale.numel() * scale.element_size()
                    + 8
                )
            else:
                out_tensors[key] = t.contiguous()
                kept_keys.append(key)
                bytes_out_kept += t.numel() * t.element_size()

            if verbose and (i % 50 == 0 or i == n - 1):
                pct = 100.0 * (i + 1) / n
                print(
                    f"  [{i+1:4d}/{n}] ({pct:5.1f}%) {key:60s}  "
                    f"quant={len(packed_keys)} kept={len(kept_keys)}",
                    flush=True,
                )

    meta = {
        "quant.format": QUANT_FORMAT,
        "quant.group": str(GROUP_SIZE),
        "quant.packed_keys": ",".join(packed_keys),
        "quant.kept_bf16_keys": ",".join(kept_keys),
    }

    tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
    save_file(out_tensors, str(tmp_out), metadata=meta)
    os.replace(tmp_out, out_path)

    elapsed = time.time() - t0
    stat_in = in_path.stat().st_size
    stat_out = out_path.stat().st_size

    if verbose:
        print()
        print("=" * 66)
        print("Quantization summary")
        print("=" * 66)
        print(f"  input  : {in_path}")
        print(f"  output : {out_path}")
        print(f"  keys   : {len(packed_keys)} packed, {len(kept_keys)} kept bf16")
        print(f"  bytes_in  (file on disk)      : {stat_in:>15,}  ({stat_in / 1e9:5.2f} GB)")
        print(f"  bytes_in  (sum of tensors)    : {bytes_in:>15,}  ({bytes_in / 1e9:5.2f} GB)")
        print(f"  bytes_out (quantized)         : {bytes_out_quant:>15,}  ({bytes_out_quant / 1e9:5.2f} GB)")
        print(f"  bytes_out (kept bf16)         : {bytes_out_kept:>15,}  ({bytes_out_kept / 1e9:5.2f} GB)")
        print(f"  bytes_out (file on disk)      : {stat_out:>15,}  ({stat_out / 1e9:5.2f} GB)")
        print(f"  compression ratio (file)      : {stat_in / stat_out:.2f}x")
        print(f"  max |dequant err|             : {max_dequant_err:.4e}")
        print(f"  elapsed                       : {elapsed:.1f}s")

    return {
        "bytes_in_file": stat_in,
        "bytes_out_file": stat_out,
        "bytes_in_tensors": bytes_in,
        "bytes_out_quant": bytes_out_quant,
        "bytes_out_kept": bytes_out_kept,
        "num_packed": len(packed_keys),
        "num_kept": len(kept_keys),
        "max_dequant_err": max_dequant_err,
        "elapsed_s": elapsed,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("input", type=Path, help="Path to input model.safetensors (bf16)")
    p.add_argument("output", type=Path, help="Path to output model.int4.safetensors")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()
    res = quantize_file(args.input, args.output, verbose=not args.quiet)
    # Also dump a JSON sidecar so CI can machine-read the summary.
    with open(str(args.output) + ".json", "w") as fj:
        json.dump(res, fj, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
