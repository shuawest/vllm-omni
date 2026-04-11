# 09 — Risks and open questions

Each item is something we currently believe is true but cannot fully verify
from desk research alone. The expected resolution column says where the
verification happens.

## Open questions to resolve on `dgxe` before writing real code

| # | Question | Why it matters | Resolution |
|---|----------|----------------|------------|
| Q1 | Is `MoshiForCausalLM` registered in the vLLM core version that the current vllm-omni pins? | Determines whether we can use `init_vllm_registered_model` or have to subclass `MoshiForCausalLM` directly. | Run `python -c "from vllm.model_executor.models.registry import ModelRegistry; print('moshi' in ModelRegistry.get_supported_archs())"` on `dgxe`. |
| Q2 | Does PersonaPlex's `config.json` have `model_type=="moshi"` or something NVIDIA-specific? | Drives whether we need a registry alias and a custom config class. | Download the config alone and inspect (no weights). |
| Q3 | Does PersonaPlex's checkpoint use the same key prefixes as `kyutai/moshiko-pytorch-bf16`? | Determines whether `WeightsMapper` is enough or if we need a one-off rename script. | `python -c "import safetensors; ..."` over the `model.safetensors.index.json`. |
| Q4 | What does `MoshiDepthDecoder` look like in the version of `transformers` we're pinning — does it expose the per-codebook step API the design assumes? | The pseudocode in `06-inputs-outputs.md` for `_run_depth_decoder` is an educated guess at the API. | Read `transformers.models.moshi.modeling_moshi.MoshiDepthDecoder` source on `dgxe`. |
| Q5 | Does `OmniGPUModelRunner._collect_additional_information_for_prefill` survive a custom-tensor payload of size `[dep_q, T]`? | Our request carries pre-encoded user audio codes via `additional_information` — need to confirm that's actually plumbed. | Read `vllm_omni/worker/gpu_ar_model_runner.py`. |
| Q6 | What is the maximum value of `max_num_seqs` we can run on a single Orin Nano with int4 weights? | Sets concurrency expectations. | Phase 4 measurement. |
| Q7 | Does `MimiModel.decode` accept a `[1, dep_q, T]` tensor (we pass dep_q=8) when the underlying RVQ has `n_q=16`? | If Mimi insists on all 16 codebooks, we have to either zero-pad or call a different decode entrypoint. | Read `transformers.MimiModel.decode` and try with `dep_q=8` codes. |
| Q8 | Are AWQ kernels in vLLM-Omni built with sm_87 in their default `TORCH_CUDA_ARCH_LIST`? | Otherwise we can't use AWQ on Orin Nano without rebuilding. | `pip show vllm` and inspect `setup.py` flags or actually run on Orin and watch for kernel-not-found errors. |

## Risks

### R1 — Depth-decoder API in transformers may not match our pseudocode

**Likelihood:** medium-high. HF transformers tends to wrap inner loops behind
`generate()` and not expose per-step methods. We may need to call
`MoshiDepthDecoder.forward(...)` with the right input shape ourselves.

**Mitigation:** Q4 above. The fallback is to copy ~80 lines of the inner loop
out of `transformers.models.moshi.modeling_moshi.MoshiForConditionalGeneration._sample`
into our model. Annoying but bounded.

### R2 — Per-frame Python overhead in the depth decoder dominates latency

**Likelihood:** medium. The depth decoder is called every 80 ms with batch
size 1, which is a worst-case for Python+PyTorch overhead. If each call costs
30 ms in Python regardless of compute, we lose realtime.

**Mitigation:** torch.compile the depth decoder once at model init. Kyutai's
own Rust runtime exists precisely because of this overhead — we may need to
JIT-compile or wrap in a `CUDAGraph` for the audio inner loop.

### R3 — vLLM's outer sampler doesn't like the empty/single-token shape we feed

**Likelihood:** low. vLLM is built around exactly this case. Listed only
because it's the first surface that breaks if our `compute_logits` returns
an unexpected shape.

**Mitigation:** mirror the shape Qwen3-Omni's thinker returns; it's a known
working pattern.

### R4 — Quantization breaks Moshi audio quality

**Likelihood:** medium. Speech models tend to be more sensitive to
quantization than text-only LLMs. AWQ at int4 might produce intelligible but
robotic-sounding audio.

**Mitigation:** start with int8 weight-only on the main decoder. Keep the
depth decoder and Mimi at bf16 always. If int4 main decoder is too lossy, fall
back to int8 + KV-cache int8 to halve the memory differently.

### R5 — Orin Nano's unified memory model doesn't behave like a discrete GPU

**Likelihood:** medium. vLLM's memory accounting was designed for discrete
GPUs and on Jetson sometimes over-/under-counts. We may see the kernel OOM
killing the Python process even though `nvidia-smi` shows headroom.

**Mitigation:** set `gpu_memory_utilization` defensively low (0.55) on the
Orin stage config and watch `dmesg` for OOM during testing. This is the
single most likely source of late-stage trouble.

### R6 — vllm-omni stage_input_processors don't carry our `additional_information` between stage 0 and stage 1

**Likelihood:** low. The mechanism is documented and used by Qwen3-TTS, but
the docs are still slightly aspirational in a couple of places.

**Mitigation:** verify with the unit test in Phase 3 step 6 before relying on
it for the real run.

### R7 — Build host (DGX Spark) and deploy host (Orin) have incompatible CUDA / GLIBC

**Likelihood:** low — both are aarch64 Linux, both are CUDA 12.x. We will use
multi-arch PyTorch wheels from NVIDIA's index.

**Mitigation:** if it bites us, fall back to building wheels separately on
each host. The plan in `08-build-and-test-plan.md` already calls for installing
on Orin from source rather than rsync'ing wheels, partly to sidestep this.

### R8 — Anything we don't yet know we don't know

**Likelihood:** by definition.

**Mitigation:** the work breakdown in `11-work-breakdown.md` keeps every step
small enough that we discover the unknown thing on a 1-day test loop, not on
a 2-week one.
