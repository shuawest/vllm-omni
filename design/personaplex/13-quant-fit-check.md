# 13 — int4 fit check on dgxe (and the two walls we hit)

This is the empirical follow-up to [`07-quantization-orin.md`](07-quantization-orin.md).
That doc projected that int4 weight-only quant of PersonaPlex would land
around 3.5 GiB, which would have fit Orin Nano 8 GB with comfortable
headroom. The actual numbers from a working end-to-end int4 path on dgxe
disagree with that projection in two important ways. This doc records
both, so the next implementer doesn't waste time re-discovering them.

## Model size: ~8.37 B params, not 7 B

Despite the marketing name `personaplex-7b-v1`, the bf16 weights file is
**16.74 GB** on disk and the parameter count is **8.37 B**:

| Component                              | Params  | bf16 GB |
| -------------------------------------- | ------- | ------- |
| Helium main transformer (32 layers)    | 6.58 B  | 13.16   |
| Depformer (8 layers, dep_q=16)         | 1.36 B  |  2.72   |
| Embeddings + output heads + norms      | ~0.43 B |  0.86   |
| **Total `model.safetensors`**          | **8.37 B** | **16.74** |
| Mimi codec (separate file)             |  0.19 B |  0.385  |

The Depformer ships with `dep_q=16` already expanded — i.e. NVIDIA's
`get_moshi_lm` "expand 0..7 → 8..15" two-patch dance is a no-op for the
PersonaPlex checkpoint. We can construct the meta skeleton with
`dep_q=16` directly and skip the patch entirely.

## Wall 1 — `nn.MultiheadAttention.in_proj_weight` is not a Linear

The first int4 packing pass quantized **every** 2-D `.weight` Parameter
in the model and produced a 5.05 GB output. The runtime loader then
crashed on the first packed key:

    ValueError: packed key 'depformer.layers.0.self_attn.in_proj_weight'
    (remapped 'main_decoder.depformer.layers.0.self_attn.in_proj_weight')
    does not end with '.weight'

…well, it does end with `.weight`, but only because `in_proj_weight` is
a single string token; the loader's contract is "every packed key must
map to the `.weight` of an `nn.Linear` submodule that has been swapped
to `Int4Linear`." `nn.MultiheadAttention.in_proj_weight` is **not** a
`Linear.weight` — it's a direct `nn.Parameter` on the MHA module
holding the flat fused QKV projection. There is no `Linear` to swap.

The quantizer was fixed to skip any 2-D Parameter whose tail name is
not literally `weight`:

```python
tail = name.rsplit(".", 1)[-1] if "." in name else name
if tail != "weight":
    return False
```

That correctness fix moves a large chunk of the model out of the int4
bucket and into the kept-bf16 bucket:

| Tensor class                                | bf16 GB |
| ------------------------------------------- | ------- |
| Depformer `self_attn.in_proj_weight` (×8)   |  1.21   |
| Helium  `self_attn.in_proj_weight` (×32)    |  3.22   |
| **MHA in_proj_weight subtotal**             | **4.43** |

Result: the corrected int4 file is **7.89 GB** (down from 16.74 GB
bf16, but well over the original ~3.5 GB projection). Quantizer summary
on the dgxe run:

    keys             : 310 packed,  165 kept bf16
    bytes_in  (file) : 16.74 GB
    bytes_out (file) :  7.89 GB
    compression      :  2.12x
    max |dequant err|: 6.51e-2

The 4.43 GB of bf16 MHA projections are **the entire reason int4 alone
no longer fits Orin Nano 8 GB**.

### Why we can't just keep packing them

`Int4Linear` is a drop-in `nn.Linear` replacement: same `forward(x)`
interface, swap is structural (replace child module). MHA holds
`in_proj_weight` as a direct `nn.Parameter` and consumes it via
`F.linear(x, self.in_proj_weight, self.in_proj_bias)` *inside* MHA's
own `forward`. There is no submodule to swap — the only way to
intercept that read is one of:

1. **`torch.nn.utils.parametrize.register_parametrization`** on the
   `in_proj_weight` parameter, with a parametrization that
   dequantizes on every read. Pro: structurally surgical, no MHA
   subclass. Con: torch's parametrize hook fires *every*
   `module.in_proj_weight` access, including non-forward paths
   (state_dict export, etc.), and the dequant happens at every
   forward.
2. **Subclass `nn.MultiheadAttention`** with an `Int4MHA` that holds
   `packed`/`scale`/`bias` buffers and rewrites `forward()` to
   dequant→F.linear inline. Pro: no parametrize side-effects, full
   control over the dequant cost (could cache once per step). Con:
   we have to keep this in lockstep with whichever MHA variant the
   moshi code uses, including its rotary / KV / mask wiring.
3. **Forward pre-hook** that swaps `in_proj_weight.data` with the
   dequanted view just before `forward()` and restores it after.
   Pro: zero MHA subclassing. Con: hideous, fights torch's
   ownership model, and the dequanted bf16 still has to live
   somewhere during forward.

None of these are quick. Estimate: 1–2 days to land + test option (1)
or (2), plus performance work to keep the dequant from dominating.

## Wall 2 — `Int4Linear.forward` is 10–13× slower than bf16

The current `Int4Linear._dequant_weight` is the deliberately-naive
baseline from `_quant_int4.py`: unpack two nibbles per byte into an
int8 tensor, subtract 8, multiply by per-group fp16 scale broadcast
across the group axis, then call `F.linear`. Steady-state perf on a
GB10 (5 warmup + 50 measured iters):

| Shape (out, in)        | int4_ms | bf16_ms | slowdown |
| ---------------------- | ------- | ------- | -------- |
| (1024, 1024)           |  0.063  |  0.005  |  11.8×   |
| (4096, 22528) `mlp_in` |  9.680  |  0.734  |  13.2×   |
| (22528, 4096) `mlp_out`|  9.643  |  0.738  |  13.1×   |
| (4096, 4096) `attn_out`|  1.623  |  0.170  |   9.6×   |
| (1024, 1024) `df_attn` |  0.062  |  0.005  |  11.7×   |

Across the 310 quantized linears the rough projection is
**~3100 ms / forward → ~0.32 fps**, against PersonaPlex's
**12.5 fps real-time target** (80 ms / frame budget).

The cause is a constellation of small launches inside `_dequant_weight`
(masked unpack, `int8` interleave, reshape, broadcast multiply,
reshape) that defeat memory bandwidth: each one is bandwidth-bound on
the packed buffer, and we touch it ~5 times per forward instead of
exactly once.

### Faster dequant options, in order of effort

1. **`torch.compile` the `_dequant_weight` body.** Free if it works;
   inductor will fuse the unpack→subtract→scale chain into one or two
   kernels. ~1 hour to try, but the int8 indexing trick may not
   compile cleanly.
2. **Hand-written Triton dequant kernel** that emits the bf16
   `[out, in]` tensor in one launch. ~half a day.
3. **Fused dequant-matmul** (Marlin / AWQ-style). One kernel that
   reads packed weights and produces `x @ W.T` directly, never
   materializing the bf16 matrix. This is the only option that
   recovers most of the bf16 throughput. ~1–2 days, vendored from
   bitsandbytes / AutoAWQ / Marlin.
4. **Cache the dequanted bf16 tensor in `Int4Linear` after first
   call.** Restores bf16 speed but throws away the runtime memory
   savings, so on Orin Nano this is equivalent to "don't quantize".
   Useful only on dgxe-class boxes where we want compressed *on
   disk* (small container image) but full speed at runtime.

## Where this leaves the Orin Nano deployment

| Variant                                              | Weight GB | Forward speed | Orin Nano fit | Real-time |
| ---------------------------------------------------- | --------- | ------------- | ------------- | --------- |
| bf16 everything                                      | 17.13     | 1.0× (ref)    | ✗             | ✓ (where it fits) |
| Current partial-int4 (310 lin, 165 kept) + naive dequant | 8.28 | ~0.08× | ✗ (over by ~0.3 GB) | ✗ |
| Current partial-int4 + cached bf16 dequant           | 17.13 (RAM) /  8.28 (disk) | ~1.0× | ✗ at runtime | ✓ |
| Full int4 (incl. MHA in_proj_weight) + naive dequant | ~3.85   | ~0.08×        | ✓ (with headroom) | ✗ |
| Full int4 + Marlin/AWQ kernel                         | ~3.85   | ~0.5–0.8×     | ✓             | ✓ (probably) |

**Bottom line.** "int4 weight-only" alone is *not* the lever the
07 design doc thought it was. To actually ship on Orin Nano 8 GB at
real-time speed, we need both:

1. A way to int4-pack `nn.MultiheadAttention.in_proj_weight` (option
   1 or 2 above), **and**
2. A fused dequant-matmul kernel to recover throughput (option 3
   above, applied to *both* `Int4Linear` and the `Int4MHA` path).

Either piece in isolation only solves one wall.

## Recommended next step

Split the work along the two walls so that the container/CI track is
not blocked on either:

- **Track A (container & CI, no quant changes).** Build
  `docker/Dockerfile.orin` against JetPack r36.4.0 / cu126 / aarch64
  with the *current* code. Wire up
  `.github/workflows/build-orin-container.yml` to push the image to
  GHCR using the workflow's own `GITHUB_TOKEN`. This is unblocked and
  is what gets us a deployable artifact regardless of which quant
  variant ends up shipping inside it. The container starts as
  bf16-only (deployable to dgxe; informs the Orin variant).
- **Track B (full int4 + fast kernel).** Land
  `Int4MHA` (option 2 above; cleaner than parametrize for our case),
  re-run the quantizer to pack `in_proj_weight`, validate end-to-end
  correctness on dgxe, then drop in a fused dequant-matmul kernel.

Track A is ~half a day. Track B is 1–2 days plus parity validation.
The two are independent.

## Files changed for the partial-int4 path (already on disk)

| File | Purpose |
| ---- | ------- |
| `design/personaplex/scripts/quantize_personaplex_int4.py` | Offline packer; produces `model.int4.safetensors` with `quant.format=int4_g128_sym_v1` metadata. |
| `vllm_omni/model_executor/models/personaplex/_quant_int4.py` | Runtime: `Int4Linear`, `swap_linears_to_int4`, `stream_load_int4_state_dict`, `is_int4_checkpoint`. |
| `vllm_omni/model_executor/models/personaplex/_moshi/__init__.py` | `build_lm_model` dispatches to int4 path when `is_int4_checkpoint(weights_path)` is true. |

These all stay correct under Track B; `Int4Linear` is the right
abstraction for the 310 ordinary linears. Track B only adds
`Int4MHA` and, eventually, a fused kernel that both classes call.

## Audit data

dgxe quantizer run, output stat:

    /home/jowest/models/personaplex-7b-v1-int4/model.int4.safetensors
    7,890,xxx,xxx bytes (7.89 GB)
    310 packed / 165 kept bf16
    max |dequant err| 6.51e-2

dgxe `Int4Linear` perf benchmark, summary:

    name                        shape     int4_ms     bf16_ms   slowdown
    small                (1024, 1024)       0.063       0.005       11.8x
    mlp_in              (4096, 22528)       9.680       0.734       13.2x
    mlp_out             (22528, 4096)       9.643       0.738       13.1x
    attn_out             (4096, 4096)       1.623       0.170        9.6x
    df_attn_out          (1024, 1024)       0.062       0.005       11.7x
