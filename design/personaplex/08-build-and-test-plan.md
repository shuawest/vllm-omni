# 08 — Build and test plan

## Phase 0 — One-time host prep on `dgxe`

```bash
# On dgxe (DGX Spark, GB10, aarch64, CUDA 12.0)
mkdir -p ~/dev/repos
cd ~/dev/repos
git clone git@github.com:shuawest/vllm-omni.git
cd vllm-omni
git checkout feat/personaplex-mvp

# vllm-omni's recommended dev install — uses uv where possible.
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e . --no-build-isolation \
    --extra-index-url https://download.pytorch.org/whl/cu121

# Sanity check the install picked up our fork's branch.
python -c "import vllm_omni, vllm_omni.version as v; print(v.__version__)"
```

Notes:
- DGX Spark ships CUDA 12.0; we use the cu121 PyTorch wheels because cu120 is
  not published. Should work; matches what NVIDIA ships in their Spark images.
- `--no-build-isolation` keeps `setup.py` from creating a side-channel build
  env that won't see local CUDA. vllm-omni's `pyproject.toml` documents this.
- If wheel build fails on aarch64 specifically, fall back to NVIDIA's
  prebuilt vllm wheel index for sbsa: documented in their JetPack notes.

## Phase 1 — Verify Moshi base loads (no PersonaPlex changes yet)

Goal: prove that the host can load and run *stock* `MoshiForConditionalGeneration`
end-to-end with the HF reference example. If this fails, our personaplex code
will fail too and we want to debug it without our own bugs in the way.

```bash
# On dgxe
source ~/dev/repos/vllm-omni/.venv/bin/activate
hf download kyutai/moshiko-pytorch-bf16  # ~14 GB
python design/personaplex/scripts/sanity_moshi_hf.py \
    --model kyutai/moshiko-pytorch-bf16 \
    --input-wav design/personaplex/scripts/test_inputs/hello.wav \
    --output-wav /tmp/moshi_hf_out.wav
```

`sanity_moshi_hf.py` is a small reference script (~50 lines) that does the
literal HF docs example: load `MoshiForConditionalGeneration`, encode user
audio with the feature extractor, generate, decode, write WAV. It is *not*
vllm-omni — it is pure HF transformers — and exists to confirm the host can
load the architecture. We will write it as part of Phase 1 work.

Pass criteria:
- Output WAV exists, > 0 bytes.
- `aplay /tmp/moshi_hf_out.wav` (or `ffmpeg`-piped to `pcm_s16le`) sounds like
  speech.

## Phase 2 — Verify PersonaPlex weights load with HF

```bash
hf download nvidia/personaplex-7b-v1
python design/personaplex/scripts/sanity_personaplex_hf.py \
    --model nvidia/personaplex-7b-v1 \
    --voice-prompt $HF_HOME/.../voices/NATF2.pt \
    --input-wav design/personaplex/scripts/test_inputs/hello.wav \
    --output-wav /tmp/pplex_hf_out.wav
```

This script may need a few extra lines compared to the Moshi sanity script if
PersonaPlex requires the voice prompt to be threaded into `generate()`. We'll
crib that from `python -m moshi.offline` in NVIDIA's repo.

Pass criteria: same — WAV exists and sounds like speech (ideally in the voice
the prompt selected).

If Phase 2 fails because of a config mismatch (e.g., `model_type` is not
`moshi`), this is where we discover it and update `05-weights-and-config.md`
with the truth.

## Phase 3 — Implement and test the unified stage

Order of work, each step a single commit on `feat/personaplex-mvp`:

1. **Skeleton classes + registry entry.** No real forward yet — just
   `pass`-bodies that raise `NotImplementedError`. Verify the registry can
   resolve `PersonaPlexUnifiedForConditionalGeneration` by name. Test with a
   one-line script that calls
   `vllm_omni.model_executor.models.registry.OmniModelRegistry`.
2. **`personaplex_mimi_decoder.py` end-to-end.** This is the *easier* stage and
   has zero coupling to the unified stage. We can test it independently by
   feeding hand-crafted codec tensors:
   ```python
   from vllm_omni.entrypoints.omni import Omni
   omni = Omni(
       model="kyutai/moshiko-pytorch-bf16",
       stage_config="personaplex_mimi_only.yaml",  # one-stage scratch config
   )
   omni.generate({"prompt": "", "additional_information": {"raw_codec": codes}})
   ```
   Pass: the decoded WAV matches what `MimiModel.decode(codes)` returns in
   pure HF.
3. **Unified stage prefill.** Implement `_embed_frames` and prefill-only
   `forward`, no decode loop. Verify that the hidden states it produces
   numerically match `MoshiForCausalLM(...).model(inputs_embeds=...)` from
   stock HF on the same inputs (within bf16 tolerance).
4. **Unified stage single decode step.** Implement `_run_depth_decoder` and
   the single-step decode path. Run for **one** new frame and compare against
   stock HF Moshi running for one new frame. This is the parity test that
   matters most; if it fails, the bug is in `_run_depth_decoder` or the
   text/audio embedding feedback.
5. **Unified stage many decode steps.** Lift the single-step test to N steps
   and check that the codec stream matches HF for N=8, 32, 100.
6. **Stage transition.** Wire `unified2mimi` and run end-to-end via
   `Omni.generate(...)`. Compare WAV against the Phase 2 stock HF output.
7. **Quantization tier 2.** Apply int8 weight quant to the main decoder via
   `compressed-tensors`. Re-run the e2e WAV test. Quality should be
   subjectively similar.

## Phase 4 — Cross-build and test on Orin Nano

This phase only starts after Phase 3 step 7 is green on dgxe.

Steps:
1. Pin tested versions of torch / transformers / vllm-omni in
   `requirements/orin_nano.txt`.
2. On Orin Nano: clone the same fork and branch, install dependencies, build
   wheels (or rsync prebuilt aarch64 wheels from dgxe).
3. Run the offline example with the Tier-3 (int4) stage config. Observe peak
   memory and qualitative audio quality.
4. Iterate on Tier-3 config if anything blows up. Document final settings in
   `stage_configs/personaplex_orin.yaml`.

## CI on the fork

Add a single new test file `tests/e2e/offline_inference/test_personaplex.py`
that runs against a deliberately tiny `MoshiConfig` (e.g., `hidden_size=64`,
`num_hidden_layers=2`, `num_codebooks=2`) so it can run on a CI runner without
the real 7B weights. This is the same trick MiMo-Audio uses for its CI tests.

The test asserts:
- Stage 0 forward returns an `OmniOutput` with `multimodal_outputs["moshi_audio_codes"]`
  of the right shape.
- Stage 1 forward decodes those codes to a positive-length waveform.
- The combined `Omni.generate` flow returns audio.

We do **not** run a real PersonaPlex run in CI. The fork's CI is hosted on
free runners; the model is too big.

## Test data

Tiny audio fixtures live under
`design/personaplex/scripts/test_inputs/` (or, once we move them, under
`tests/data/personaplex/`):

- `hello.wav` — 2 s of "Hello, can you help me?" at 24 kHz mono.
- `silence.wav` — 1 s of silence at 24 kHz mono.

These are checked into the repo because they're ≤ 100 KB each. Recording them
ourselves keeps us out of any licensing question with public datasets.
