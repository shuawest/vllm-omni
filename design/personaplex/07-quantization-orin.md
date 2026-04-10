# 07 — Quantization and the Orin Nano memory budget

## The budget

Jetson Orin Nano 8 GB shares system + GPU memory in one 8 GiB unified pool.
Realistic budget after the OS, container runtime, and the vLLM-Omni Python
process:

| Reservation             | Approx GiB |
| ----------------------- | ---------- |
| OS + idle services      | 0.6        |
| Python + torch + cuda   | 1.2        |
| Mimi codec + tokenizer  | 0.3        |
| Audio buffers (PCM)     | 0.2        |
| KV cache (Helium, 8k ctx, dep_q audio extra) | 1.0–1.5 |
| **Available for weights** | **≈ 4.2–4.7 GiB** |

PersonaPlex-7B weights:

| Precision | Weight bytes/param | Total weights |
| --------- | ------------------ | ------------- |
| bf16      | 2                  | ~14 GiB       |
| int8      | 1                  | ~7 GiB        |
| int4      | 0.5                | ~3.5 GiB      |
| AWQ-int4  | 0.5 + scales       | ~3.7 GiB      |

**Conclusion: bf16 is impossible on the Orin Nano. int8 is over-budget unless we
swap aggressively. int4 is the only realistic target.**

## Tier plan

### Tier 1 — bf16 on DGX Spark (proves correctness)

- No quant. Standard `torch_dtype=bfloat16` load.
- Used to prove the unified-stage forward pass produces the right audio codes
  before we touch quantization.
- Will live in CI on dgxe only; never deployed to Orin.

### Tier 2 — int8 weight-only on DGX Spark (over-budget on Orin, but useful step)

- Use vLLM-Omni's `compressed-tensors` config (the same path Qwen3-Omni / MiMo
  use; see `vllm_omni/quantization/component_config.py`).
- Quantize the main decoder only. Leave the depth decoder and Mimi in bf16
  because they're tiny and quantization noise hurts them more than it helps.
- Expected weight footprint: ~7 GiB → still doesn't fit Orin in unified RAM
  with KV cache, but it's a useful intermediate to verify quantization plumbing.

### Tier 3 — int4 (AWQ or GPTQ) on Orin Nano

- Use AWQ on the main decoder. Depth decoder + Mimi stay bf16.
- Need a calibration set: a few minutes of conversational English from the
  same Fisher distribution PersonaPlex was trained on (or any clean English
  speech corpus we already have on `dgxe`).
- AWQ kernels: vllm-omni inherits vLLM's AWQ marlin kernels which require
  sm_80+. Orin Nano is sm_87. ✓
- Build implication: `TORCH_CUDA_ARCH_LIST="8.7"` when building wheels for the
  Orin Nano deployment.

### Tier 4 — emergency fallback

If int4 doesn't fit or destroys quality:

1. **Per-layer offload.** Use `accelerate`'s CPU offload. Slow but functional.
   Already supported by PersonaPlex's reference inference (see
   `pip install accelerate` line in their README). vLLM-Omni does *not*
   natively support offloaded layers, so this would be a "Phase 2 if needed"
   item, not Phase 1.
2. **Smaller context.** Reduce `max_model_len` from 8192 to 4096 to halve KV
   cache footprint. This caps Moshi turn lengths at ~5 minutes which is fine.
3. **Drop to 7B int4 + KV cache int8.** vLLM supports int8 KV cache; halves
   the KV reservation.

## Quantization config sketch

`vllm_omni/quantization/component_config.py` already has the per-component
pattern we need. The PersonaPlex stage YAML for Orin would look like:

```yaml
# stage_configs/personaplex_orin_int4.yaml
stage_args:
  - stage_id: 0
    engine_args:
      ...
      quantization: awq_marlin
      hf_overrides:
        component_quant:
          main_decoder: awq        # int4 AWQ
          depth_decoder: null      # keep bf16
          audio_embed: null
```

The exact `component_quant` schema depends on what
`ComponentQuantizationConfig` accepts in the current vllm-omni version. We will
verify that on `dgxe` after the bf16 tier-1 path is working.

## What we measure

For each tier, on each host, the build/test plan records:

1. **Peak GPU memory** (`nvidia-smi --query-gpu=memory.used --format=csv -l 1`).
2. **Tokens/s on Helium** (frames/s × 9 tokens/frame, where 9 = 1 text + 8 audio).
3. **Subjective audio quality** (does it sound like English? does it sound like
   PersonaPlex's voice prompts?). No formal MOS in Phase 1 — it's not worth the
   effort until we know the basic path works.
4. **Roundtrip latency** for a 5 s user prompt → 5 s response.

These numbers feed into the work-breakdown checklist (`11-work-breakdown.md`)
to decide whether Phase 1 is "done enough" to ship to Orin or whether we need
to iterate further.

## Note on Jetson-specific peculiarities

- Jetson uses **unified memory**. `torch.cuda.empty_cache()` and
  `gpu_memory_utilization` mean different things than on a discrete GPU. We
  should set `gpu_memory_utilization` to ~0.5–0.6 (not 0.9) on Orin to leave
  headroom for the OS and audio I/O. The stage YAML for Orin will reflect this.
- vLLM's CUDA-graph capture has historically been finicky on Jetson. Start
  with `enforce_eager: true` everywhere on Orin and only enable graphs once
  the model is otherwise stable.
- The Jetson PyTorch wheels NVIDIA ships are usually slightly older than the
  pip wheels for x86_64. Pin torch to a version that matches both (`2.4.x` is
  the current safe bet for JetPack 6 + dgxe Spark).
