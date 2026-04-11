# 00 — Context and constraints

## Why this work

The target application is a disconnected voice robot on a Jetson Orin Nano 8 GB.
Two qualitative properties motivated choosing PersonaPlex over a cascaded
ASR + LLM + TTS pipeline:

1. **Natural interruption handling** from Moshi's dual-stream, full-duplex design.
2. **Low-latency turn-taking** (160 ms theoretical on the Moshi architecture).

vLLM-Omni is an attractive runtime because it already owns most of the pieces we
need: paged-KV attention, disaggregated multi-stage serving, OpenAI-compatible
serving, multimodal input processors. It does not currently support any
Moshi-family model. Issue
[vllm-project/vllm-omni#1335](https://github.com/vllm-project/vllm-omni/issues/1335)
asks the community for exactly this — a turn-based MVP first, with full-duplex
reserved for a later phase. We are following the same phasing.

## Hardware targets

| Host                 | Role                              | Arch        | CUDA        | Memory  |
| -------------------- | --------------------------------- | ----------- | ----------- | ------- |
| DGX Spark (`dgxe`)   | Build host + primary test target  | aarch64 GB10 (Blackwell) | 12.0        | 119 GiB |
| Jetson Orin Nano 8 GB | Final deployment                  | aarch64 Ampere | 12.2 / JetPack 6 | 8 GiB unified |
| MacBook (`orinpersonaplex`) | Source editor / planning host   | arm64 (darwin) | n/a  | n/a     |

Both accelerated hosts are ARM64, which is the single biggest piece of good news
for portability — wheels built on DGX Spark have a very good chance of running on
Orin Nano with only CUDA / compute-capability differences to resolve. DGX Spark is
sm_100 (Blackwell datacenter) while Orin Nano is sm_87 (Ampere Jetson), so we must
build any CUDA extensions with multi-arch flags (`TORCH_CUDA_ARCH_LIST="8.7;10.0"`)
or build separately on each host.

## Constraints

### Memory (the hardest one)

PersonaPlex-7B-v1 in bf16 is ~14 GiB of weights. The Orin Nano has 8 GiB of
**unified** memory shared between CPU and GPU. Naïve bf16 loading is impossible.
Working targets:

- **Tier 1 (MVP-on-Spark):** bf16 everything, no quantization. Will not fit on
  Orin; used to prove correctness.
- **Tier 2 (Orin-feasible):** W8A16 (int8 weights, bf16 activations) via
  `vllm-omni` native `BitsAndBytesConfig` or `compressed-tensors`. Leaves ~7 GiB
  for weights + KV cache + audio buffers. Tight but possible.
- **Tier 3 (Orin-comfortable):** W4A16 via AWQ or GPTQ. ~3.5 GiB for weights.
  Quality uncertain until we measure.

vLLM-Omni already has quantization infrastructure (`vllm_omni/quantization/`) and
`MiMoAudio` uses per-component quantization configs, which is the pattern we will
reuse.

### Latency

MVP target on DGX Spark: generate 5 s of audio in ≤ 5 s wall-clock (1× real time).
MVP target on Orin Nano with int8: ≤ 2× real time. Full-duplex targets (160 ms)
are Phase 2 territory.

### Disconnected operation

The robot has no network. All model assets, tokenizers, and Mimi weights must be
pre-downloaded to local disk. No `trust_remote_code` download-at-first-run.

## Non-goals

- **Matching the Kyutai Rust runtime's latency.** We're trading raw latency for
  vLLM-Omni's serving, batching, and OpenAI-API story.
- **Matching PersonaPlex's full-duplex behavior in Phase 1.** HF's
  `MoshiForConditionalGeneration.generate()` explicitly "assumes the user is
  producing blank audio" during generation. Phase 1 inherits that.
- **Upstreaming to `vllm-project/vllm-omni`.** This plan exists on the fork. Code
  quality still follows upstream conventions so a future rebase / upstream is
  cheap, but no PR to main is in scope.

## Success criteria for Phase 1

1. `Omni(model="nvidia/personaplex-7b-v1", stage_config="personaplex.yaml")`
   starts without error on DGX Spark.
2. An offline example (`examples/offline_inference/personaplex/end2end.py`) takes
   a `.wav` user prompt and writes a `.wav` Moshi response.
3. Generated audio is intelligible (qualitative; measure later).
4. At least one tier of quantization (Tier 2 or Tier 3) runs end-to-end on the
   DGX Spark with the same offline example.
5. Minimal pytest that exercises the stage plumbing on a dummy tiny Moshi config
   so CI on the fork can stay green without the real 7B weights.
