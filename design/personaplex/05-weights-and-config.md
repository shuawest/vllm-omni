# 05 — Weights, config, and tokenizer

> **⚠ This doc is LARGELY OBSOLETE — see
> [`12-dgxe-findings.md`](12-dgxe-findings.md).**
>
> The WeightsMapper strategy, the HF-Moshi prefix mappings, and the
> `config.json` expectations in this doc were all based on PersonaPlex
> following the HuggingFace `transformers.MoshiConfig` / `MoshiForConditionalGeneration`
> path. It does not. The real situation:
>
> - `config.json` is only `{"model_type": "personaplex", "version": "7b-v1"}`.
>   All architecture constants come from NVIDIA's `loaders.py::_lm_kwargs`
>   (see doc 12 §"LMModel hyperparameters"), which we mirror in our own
>   `configuration_personaplex.py` dataclass.
> - Checkpoint prefixes are Kyutai-native (`transformer.`, `depformer.`,
>   `emb.`, `linears.`, `depformer_in.`, `depformer_emb.`, `depformer_text_emb.`,
>   `text_emb.`, `text_linear.`, `out_norm.`). There is **no**
>   `model.decoder.`, `model.depth_decoder.`, `lm_head.`, or `audio_encoder.`
>   prefix. The HF `hf_to_vllm_mapper` in this doc is wrong.
> - Mimi weights are a separate file, `tokenizer-*.safetensors`, not packed
>   under `audio_encoder.*` in the main `model.safetensors`.
> - `trust_remote_code=false` is still correct — but the reason is that we
>   vendor the model code ourselves under
>   `vllm_omni/model_executor/models/personaplex/_moshi/`, not that the HF
>   classes handle it.
>
> The voice-prompt section at the bottom is still broadly correct.
>
> For the authoritative weight-loading strategy, read
> [`12-dgxe-findings.md`](12-dgxe-findings.md) §"Weight loading maps Kyutai
> → our class directly".

## Checkpoint layout

PersonaPlex is distributed from `nvidia/personaplex-7b-v1` on the HuggingFace
Hub. Expected layout (to verify on first run on `dgxe`):

```
nvidia/personaplex-7b-v1/
├── config.json                    # MoshiConfig JSON
├── tokenizer.json / tokenizer.model  # SentencePiece text tokenizer from Helium
├── special_tokens_map.json
├── pytorch_model.bin   (or *.safetensors)
├── mimi_model.safetensors          # (sometimes packed into the main model)
├── voices/                         # NVIDIA-added voice prompt tensors
│   └── NATF2.pt
└── README.md
```

NVIDIA's [personaplex repo README](https://github.com/NVIDIA/personaplex) shows
an offline-mode invocation that expects:

```bash
python -m moshi.offline --voice-prompt "NATF2.pt" --input-wav "in.wav" --output-wav "out.wav"
```

That confirms `.pt` voice prompt files live alongside the checkpoint. We will
reuse them exactly — no re-packaging.

## `config.json` expectations

We expect the config JSON to have:

- `"model_type": "moshi"` (or possibly `"personaplex"` if NVIDIA renamed). If
  it's the latter, we alias in the registry.
- `"architectures": ["MoshiForConditionalGeneration"]` (or PersonaPlex-branded).
- A nested `"audio_encoder_config"` block with `"model_type": "mimi"`. This is
  how `transformers.MoshiConfig.from_audio_encoder_config` is designed to work.
- Standard Moshi fields: `hidden_size`, `num_hidden_layers`,
  `num_attention_heads`, `num_codebooks`, `audio_vocab_size`,
  `max_position_embeddings`, `rope_parameters`.

**Verification task (on `dgxe`):** the first thing the
`08-build-and-test-plan.md` build script does is download `config.json` only
and print the key fields. If anything deviates from Moshi-standard, we update
the plan before writing more code.

## `trust_remote_code`

Set to **`false`** in the stage config YAML. Rationale:

1. Kyutai's `moshi` Python package is not on the HF Hub as `modeling_*.py`
   remote code. The model relies on `transformers` native classes.
2. The robot target is network-disconnected, so downloading remote code on
   first run is a non-starter.
3. Any custom behavior PersonaPlex needs should live inside our
   `vllm_omni/model_executor/models/personaplex/` package, not in the HF repo.

If it later turns out PersonaPlex does ship a custom `modeling_personaplex.py`,
we respond by vendoring the diff against stock Moshi into our own module and
keeping `trust_remote_code=false`.

## `WeightsMapper` strategy

The HF Moshi checkpoint uses these top-level prefixes (checked against the
transformers source):

- `model.decoder.*` → the 7B Helium temporal transformer. Maps to
  `main_decoder.model.*` in our class.
- `model.decoder.embed_tokens.*` → text token embeddings.
- `model.audio_tokens_embeds.{i}.*` → per-codebook audio embedding tables for
  the *main decoder's* input side. Maps to `audio_embed[{i}]`.
- `model.depth_decoder.*` → the 6-layer depth transformer. Maps to
  `depth_decoder.*`.
- `lm_head.*` → text logits head. Maps to `main_decoder.lm_head.*`.
- `audio_encoder.*` → Mimi. Only loaded in the Mimi decoder stage; the unified
  stage filters these out.

Full mapping (goes into `personaplex_unified.py`):

```python
hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={
    "model.decoder.":           "main_decoder.model.",
    "model.audio_tokens_embeds.": "audio_embed.",
    "model.depth_decoder.":     "depth_decoder.",
    "lm_head.":                 "main_decoder.lm_head.",
    # The unified stage discards audio_encoder.* — Mimi stage owns those.
    "audio_encoder.":           None,
})
```

We need to verify that `AutoWeightsLoader` supports a `None` target (drop) in
the mapper — if not, we pre-filter the iterator before handing it to the loader
like `fish_speech_slow_ar.py` does.

For the Mimi decoder stage:

```python
hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={
    "audio_encoder.": "mimi.",
})
# plus: discard everything not under audio_encoder.
```

## Tokenizer

Moshi's text tokenizer is a standard SentencePiece-shaped tokenizer bundled with
the checkpoint, identical between `kyutai/moshiko-pytorch-bf16` and
`nvidia/personaplex-7b-v1`. vLLM-Omni's tokenizer auto-loading (`vllm_omni/tokenizers/`)
should handle it without modification because it inherits vLLM's
`get_tokenizer` path.

Special tokens we care about (to confirm against the actual config):

- `<pad>` — used to pad the text stream between enunciations (Moshi's
  "inner monologue" trick).
- `<epad>` — end-of-utterance silence token.
- User/Moshi audio codebook tokens use their own vocab space and are not part
  of the SentencePiece tokenizer.

## Voice prompts

NVIDIA's `voices/NATF2.pt` is a pre-encoded Mimi codebook prompt that
establishes the target voice before generation. In the reference moshi.offline
script it is loaded as a tensor and concatenated to `moshi_audio_codes` before
generation.

For our MVP we expose a `--voice-prompt` CLI flag on
`examples/offline_inference/personaplex/end2end.py` that loads the `.pt` and
passes it through `OmniTokensPrompt.additional_information["voice_prompt_codes"]`.
The unified stage reads that key during prefill and concatenates it onto the
frame history.

## Summary of asset layout on the build/test hosts

```
# On dgxe (DGX Spark)
~/dev/repos/orinpersonaplex/vllm-omni/   # git clone of the fork
$HF_HOME/hub/models--nvidia--personaplex-7b-v1/   # downloaded once
$HF_HOME/hub/models--kyutai--moshiko-pytorch-bf16/  # optional, for smoke tests
```

```
# On Orin Nano (eventual deployment)
/opt/personaplex/
├── vllm-omni/                    # rsync'd from dgxe after build
└── models/personaplex-7b-v1/     # copied, pre-quantized
```
