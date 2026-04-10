# 12 — dgxe findings (reality check)

This document records what we actually learned about PersonaPlex once the
checkpoint and NVIDIA's reference code were in hand on `dgxe`. Several of the
assumptions baked into docs 01, 02, 04, and 05 turned out to be wrong. Rather
than silently rewrite those docs, we keep them as the original design intent
and use this doc as the authoritative errata. Banners at the top of the
affected docs forward-pointer here.

**Source of truth for the MVP implementation: this file + the actual code
under `vllm_omni/model_executor/models/personaplex/` once it exists.**

## TL;DR — What changed

| Assumption (docs 01/02/04/05) | Reality (dgxe) |
|---|---|
| PersonaPlex loads via `transformers.MoshiForConditionalGeneration`. | **No.** Ships a minimal `config.json` (`{"model_type": "personaplex", "version": "7b-v1"}`) and Kyutai-native safetensor keys. No `architectures` field, no HF class wiring. |
| `config.json` is a `MoshiConfig` JSON. | `config.json` is **two fields**. All architecture numbers are hardcoded in NVIDIA's `loaders.py::_lm_kwargs`. |
| Checkpoint keys follow HF naming (`model.decoder.*`, `model.depth_decoder.*`, `lm_head.*`, `audio_encoder.*`). | Checkpoint keys follow Kyutai naming: `transformer.*`, `depformer.*`, `emb.*`, `linears.*`, `depformer_in.*`, `depformer_emb.*`, `depformer_text_emb.*`, `text_emb.*`, `text_linear.*`, `out_norm.*`. **No `audio_encoder.*` prefix at all** — Mimi is a separate file (`tokenizer-e351c8d8-checkpoint125.safetensors`). |
| `dep_q == 8` (one audio stream: Moshi). | **`dep_q == 16`** (two audio streams: 8 Moshi + 8 user). PersonaPlex is a true dual-stream model. `n_q == 17` (1 text + 16 audio). |
| `num_codebooks == 8` corresponds to Moshi-only. | `num_codebooks == 17`. `AUDIO_TOKENS_PER_STREAM == 8` splits the two audio streams. |
| `WeightsMapper` from HF-Moshi to our class names is sufficient. | Not applicable — we have to map Kyutai-native → our names directly. There is no HF-Moshi intermediate form. |
| The depth decoder API from HF `MoshiDepthDecoder` is our target. | We target NVIDIA's `LMModel.forward_depformer(cb_index, sequence, transformer_out)` instead. Different method signature, different weight layout. |

## What PersonaPlex actually is

Verified on `dgxe:~/.cache/huggingface/hub/models--nvidia--personaplex-7b-v1/`:

### Directory layout

```
snapshots/<hash>/
├── config.json                                  # 2 fields only
├── model.safetensors                            # LMModel weights (Kyutai keys)
├── model.safetensors.index.json                 # 475 key index
├── tokenizer-e351c8d8-checkpoint125.safetensors # Mimi codec weights
├── tokenizer_spm_32k_3.model                    # SentencePiece text tokenizer
├── voices/                                      # Pre-encoded Mimi voice prompts
│   ├── NATF0.pt ... NATF3.pt
│   ├── NATM0.pt ... NATM3.pt
│   ├── VARF0.pt ...
│   └── ...
└── dist.tgz                                     # Raw NVIDIA dist archive
```

### config.json

```json
{
  "model_type": "personaplex",
  "version": "7b-v1"
}
```

That's the whole file. No architectures, no hidden_size, no num_layers, no
num_codebooks. This is **not** a HuggingFace-style config.

Implication: vllm-omni cannot use `AutoConfig.from_pretrained` to pick the
architecture. The fork's `OmniModelRegistry` entry has to match on
`model_type == "personaplex"` directly, and we have to supply the architecture
constants ourselves (either vendored from NVIDIA's `_lm_kwargs` or lifted into
a new `configuration_personaplex.py`).

### LMModel hyperparameters

From `~/personaplex/moshi/moshi/models/loaders.py` on `dgxe`:

```python
_lm_kwargs = {
    "dim": 4096,
    "text_card": 32000,
    "existing_text_padding_id": 3,
    "n_q": 16,                      # overridden to 16 at load time anyway
    "dep_q": 8,                     # overridden to 16 at load time (dual-stream)
    "card": 2048,
    "num_heads": 32,
    "num_layers": 32,
    "hidden_scale": 4.125,
    "context": 3000,
    "gating": "silu",
    "norm": "rms_norm_f32",
    "positional_embedding": "rope",
    "depformer_dim": 1024,
    "depformer_num_heads": 16,
    "depformer_num_layers": 6,
    "depformer_multi_linear": True,
    "depformer_weights_per_step": True,
    "delays": [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],  # 17 entries
}
```

Key facts:

- **17 total channels per frame:** 1 text stream (delay 0) + 16 audio
  codebooks (delays [0,1,1,1,1,1,1,1, 0,1,1,1,1,1,1,1]).
- The 16 audio codebooks split into two halves of 8:
  - Codebooks `[0..7]`: Moshi's own output audio stream.
  - Codebooks `[8..15]`: user's input audio stream (simultaneously modeled).
- `dep_q == 16` means the depth decoder emits **all 16 audio codebooks per
  frame**, not 8.
- `AUDIO_TOKENS_PER_STREAM == 8` is the constant that splits Moshi-audio from
  user-audio inside `LMGen.prepare_step_input`.

### Checkpoint prefix inventory

From `model.safetensors.index.json` (475 keys total):

| Prefix                | # keys | Role                                                       |
|-----------------------|-------:|------------------------------------------------------------|
| `transformer.*`       |    192 | Helium main decoder (32 layers).                           |
| `depformer.*`         |    216 | Depth decoder transformer (6 layers × 16 step variants).   |
| `emb.*`               |     16 | Per-codebook audio embedding tables on the **main** side.  |
| `linears.*`           |     16 | Per-codebook audio output heads on the **depth** side.     |
| `depformer_in.*`      |     16 | Per-codebook input projection (multi_linear=True).         |
| `depformer_emb.*`     |     15 | Per-step audio embedding tables on the **depth** side.     |
| `depformer_text_emb.*`|      1 | Text embedding used by the depth decoder (cb 0 input).     |
| `text_emb.*`          |      1 | Text embedding used by the main decoder.                   |
| `text_linear.*`       |      1 | Text output head on the main decoder.                      |
| `out_norm.*`          |      1 | Final RMSNorm on the main decoder.                         |

Note how **none** of these match HF transformers' Moshi prefixes
(`model.decoder.*`, `model.depth_decoder.*`, `audio_encoder.*`, etc.).

Also note: `depformer_weights_per_step=True` means the 6-layer depth decoder
has separate weights for each of the 16 codebook positions → effectively 96
layer-copies. That's what makes `depformer.*` 216 keys instead of ~36.

### NVIDIA's LMModel forward pass (the bit we need to replicate)

From `~/personaplex/moshi/moshi/models/lm.py`:

```python
class LMModel(StreamingContainer):
    def embed_codes(self, input_sequence):
        # input_sequence: [B, n_q+1, T] with text at row 0, audio at rows 1..n_q.
        text_tokens  = input_sequence[:, 0]          # [B, T]
        audio_tokens = input_sequence[:, 1:]         # [B, n_q, T]
        text_emb  = self.text_emb(text_tokens)       # [B, T, dim]
        audio_emb = sum(self.emb[i](audio_tokens[:, i]) for i in range(n_q))
        return text_emb + audio_emb                   # [B, T, dim]

    def forward_embeddings(self, input_embeddings, positions=None):
        transformer_out = self.transformer(input_embeddings, positions=positions)
        transformer_out = self.out_norm(transformer_out)
        text_logits     = self.text_linear(transformer_out)
        return transformer_out, text_logits

    def forward_depformer(self, cb_index: int, sequence, transformer_out):
        # sequence: the token JUST sampled for position cb_index
        #   - cb 0: text token from text_linear.argmax/sampling
        #   - cb 1..dep_q-1: audio codebook token from linears[cb-1] sampling
        depformer_input = transformer_out
        if self.depformer_multi_linear:
            depformer_input = self.depformer_in[cb_index](depformer_input)
        else:
            depformer_input = self.depformer_in[0](depformer_input)

        if cb_index == 0:
            token_emb = self.depformer_text_emb(sequence[:, 0])
        else:
            token_emb = self.depformer_emb[cb_index - 1](sequence[:, 0])

        depformer_input = depformer_input + token_emb
        out = self.depformer(depformer_input, cross=None)    # shared across steps
        logits = self.linears[cb_index](out)                 # per-cb output head
        return logits                                         # [B, 1, card]
```

And the outer generation loop (in `LMGen`):

```python
def _init_streaming_state(self, batch_size):
    # Rolling cache: (B, num_codebooks, max_delay + 3)
    # Rows layout: [text, moshi_audio x AUDIO_TOKENS_PER_STREAM,
    #               user_audio  x AUDIO_TOKENS_PER_STREAM]
    self.cache = torch.full((B, self.num_codebooks, CT), ungenerated_id)

def step(self):
    # Each call = one 80ms frame.
    # 1. Read input_sequence from self.cache at (offset + delay) % CT
    #    for each row.
    # 2. embedding = embed_codes(input_sequence)
    # 3. transformer_out, text_logits = forward_embeddings(embedding, positions)
    # 4. Sample text token from text_logits.
    # 5. For cb in 1..dep_q:     # PersonaPlex: dep_q == 16
    #        logits = forward_depformer(cb-1, prev_sampled_tok, transformer_out)
    #        sampled[cb] = sample(logits)
    # 6. Write sampled text + sampled audio into cache at next positions.
    # 7. Return the Moshi-audio slice (rows 1..AUDIO_TOKENS_PER_STREAM).
```

Important properties of the loop:

- Every frame, the text token goes through `depformer_text_emb` and feeds the
  depth decoder at `cb_index=0`. Subsequent audio tokens feed at `cb_index=1..15`.
- **User-audio codebooks are still sampled even in "turn-based" offline mode.**
  NVIDIA's offline script zeroes the user-audio rows of the cache for the user's
  turn and then just discards the user-audio slice of the output.
- The depth decoder's 6-layer transformer uses **per-step weights**
  (`depformer_weights_per_step=True`), but is otherwise stateless across frames
  — its KV cache is local to the 16-step inner loop.
- NVIDIA's implementation wraps `forward_codes`, `forward_embeddings`, and the
  inner `depformer_step` in `CUDAGraphed(...)`, which is the main reason it
  hits realtime. On vLLM-Omni we'll want our own CUDA graph / torch.compile
  strategy.

### Mimi codec (tokenizer-*.safetensors)

TODO — need to re-SSH to dgxe to confirm. From NVIDIA's `loaders.py::get_mimi`
we know:

- It is loaded with `model.set_num_codebooks(8)` after load, so by default the
  decoder consumes 8 codebooks.
- It is a **separate safetensors file**, not packed into `model.safetensors`.
- Our Mimi decoder stage will load from `tokenizer-*.safetensors`, not from the
  main `model.safetensors`.

Outstanding question: does PersonaPlex rely on the `set_num_codebooks(8)` path
because the Mimi decoder is only used with the Moshi-audio half (8 codebooks),
or do we need all 16 for any downstream purpose? My current best guess is
8-codebook decode is all we need for audio output, but we should verify by
reading `compression.py` and running NVIDIA's offline example.

## Implementation strategy implications

Given the above, here's the revised strategy:

### 1. Do not use HF transformers for the LMModel.

The `transformers.MoshiForConditionalGeneration` path is dead for
PersonaPlex. We instead **vendor** the minimum surface of NVIDIA's
`moshi_personaplex` fork into vllm-omni.

Two options for the vendoring scope:

#### Option V1 — Depend on `moshi_personaplex` as a pip package

- Add `moshi_personaplex @ git+https://github.com/NVIDIA/personaplex.git#subdirectory=moshi`
  (or similar, TBD) to a new `requirements/personaplex.txt`.
- Import `LMModel`, `LMGen`, and `loaders._lm_kwargs` directly.
- Pros: less code duplication, picks up NVIDIA fixes.
- Cons: extra pip dependency in a tight robot build; NVIDIA may change the API
  out from under us; no way to pre-quantize for AWQ kernels without monkey-patching.

#### Option V2 — Vendor the files into `vllm_omni/model_executor/models/personaplex/_moshi/`

- Copy `lm.py`, `loaders.py`, `compression.py`, and the minimum streaming
  utilities into a subpackage.
- Strip CUDA-graph wrappers and replace them with vllm-omni's own
  `CUDAGraphWrapper` / `torch.compile` path.
- Add a `NOTICE.txt` documenting the upstream source and commit hash.
- Pros: we control the quant surface; pip install of vllm-omni has no extra deps;
  Orin Nano deploy is fully self-contained.
- Cons: ~2000 LOC of vendored code to keep current; manual upstream sync.

**Decision: Option V2 (vendor) — executed in two phases.** The
disconnected-robot target is the deciding factor: every extra pip dep is a
new thing that might not build on aarch64 Orin, and vendoring lets us patch
the LMModel for vLLM paged-KV without upstream approval. Vendored code goes
under `vllm_omni/model_executor/models/personaplex/_moshi/` with a clear
`NOTICE.txt`. This is the same pattern MiMo-Audio uses for its vendored
components.

#### Two-phase execution

Vendoring the full NVIDIA `moshi` dependency closure up front is a 30+ file
port (`lm.py`, `compression.py`, `loaders.py`, plus `modules/transformer.py`,
`modules/seanet.py`, `modules/streaming.py`, `modules/conv.py`,
`modules/rope.py`, `modules/gating.py`, `quantization/*.py`, and several
`utils/*.py` files — total ~2000 LOC). Doing that in one commit blocks all
other progress and concentrates risk. Instead we split the decision into two
phases with a **single point of indirection** so the eventual vendoring is a
one-file flip:

- **Phase 1 — thin shim (current).** `_moshi/__init__.py` provides lazy
  re-exports (`LMModel`, `LMGen`, `MimiModel`) and factory helpers
  (`build_lm_model`, `build_mimi_codec`) that wrap NVIDIA's
  `moshi.models.loaders.get_moshi_lm` and `get_mimi`. The consumer classes
  (`personaplex_unified.py`, `personaplex_mimi_decoder.py`) import *only*
  from `._moshi`, never directly from `moshi.*`. On dgxe, the `moshi`
  package is installed editable from `~/personaplex/moshi` inside the
  vllm-omni dev venv; no source is copied into the repo yet. This is the
  right tradeoff for iterating quickly against the real NVIDIA sources
  while the stage-0 forward path stabilizes.

- **Phase 2 — frozen vendored subset (Orin Nano deployment).** At the point
  we actually ship to the disconnected robot, we copy the minimum file
  closure listed above under `_moshi/` (with `NOTICE.txt` and the upstream
  commit hash frozen), apply the three mandatory modifications (strip
  `CUDAGraphed`, retarget `_lm_kwargs` at `PersonaPlexConfig`, rewrite
  cross-file imports), and remove the NVIDIA pip dependency from the robot
  build. Because consumers only touch `._moshi`, this phase requires
  editing one file (`_moshi/__init__.py`) — the lazy `__getattr__` becomes
  a plain `from ._lm import LMModel` etc.

This split means Phase 1 gives us a fully working dgxe integration without
committing to the full vendor-and-strip pass, and Phase 2 becomes a focused
commit whose diff is contained to `_moshi/`. See `_moshi/NOTICE.txt` for the
implementation contract.

### 2. `configuration_personaplex.py` is a hardcoded dataclass.

There is no HF config to adapt. Instead, the file contains:

```python
@dataclass
class PersonaPlexConfig:
    # LMModel (main + depth decoder) hyperparameters.
    dim: int = 4096
    text_card: int = 32000
    existing_text_padding_id: int = 3
    n_q: int = 16
    dep_q: int = 16
    card: int = 2048
    num_heads: int = 32
    num_layers: int = 32
    hidden_scale: float = 4.125
    context: int = 3000
    depformer_dim: int = 1024
    depformer_num_heads: int = 16
    depformer_num_layers: int = 6
    depformer_multi_linear: bool = True
    depformer_weights_per_step: bool = True
    delays: tuple[int, ...] = (0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1)
    AUDIO_TOKENS_PER_STREAM: int = 8

    # Inference-time knobs.
    audio_temperature: float = 0.8
    text_temperature: float = 0.7
    audio_top_k: int = 250
    text_top_k: int = 25

    @property
    def num_codebooks(self) -> int:
        return self.n_q + 1  # +1 for text row
```

This can still be populated from the HF `config.json` if NVIDIA starts shipping
a real config, but the defaults above are the source of truth for v1.

### 3. Weight loading maps Kyutai → our class directly.

Forget `WeightsMapper`. We iterate the safetensors file and dispatch by prefix:

```python
PREFIX_ROUTING = {
    "transformer.":        "main_decoder.transformer.",
    "text_emb.":           "main_decoder.text_emb.",
    "text_linear.":        "main_decoder.text_linear.",
    "out_norm.":           "main_decoder.out_norm.",
    "emb.":                "main_decoder.emb.",        # ModuleList
    "depformer.":          "depth_decoder.depformer.",
    "depformer_in.":       "depth_decoder.depformer_in.",
    "depformer_emb.":      "depth_decoder.depformer_emb.",
    "depformer_text_emb.": "depth_decoder.depformer_text_emb.",
    "linears.":            "depth_decoder.linears.",
}
```

This replaces the `hf_to_vllm_mapper` `WeightsMapper` in doc 04.

### 4. Mimi decoder stage loads from a separate file.

The Mimi codec lives in `tokenizer-*.safetensors`, not `model.safetensors`.
The `PersonaPlexMimiDecoder` stage's `load_weights` routine has to locate that
file by glob (`tokenizer-*.safetensors`) from the model snapshot directory
and load from it directly — it is **not** part of the stage 0 `load_weights`
iterator.

Because vLLM-Omni's normal `load_weights` stream gives us the main
`model.safetensors` iterator, we have to sidestep that for Mimi. The simplest
approach mirrors Qwen3-TTS's code2wav loading:

- Stage 0 `load_weights` consumes `model.safetensors` and ignores nothing
  (it's all LMModel).
- Stage 1 `load_weights` is overridden to skip the passed iterator entirely
  and open `tokenizer-*.safetensors` itself via `safetensors.torch.load_file`.

### 5. `dep_q` changes propagate everywhere.

Anywhere doc 06 says "run the depth decoder for 8 steps", read "16 steps".
Anywhere we talked about collecting "`[8, T]` audio codes", it's `[16, T]` in
the buffer; we `[:8, :]`-slice to get the Moshi-audio half that the Mimi
decoder actually consumes. The user-audio half is written to but discarded in
turn-based mode.

This also means the per-frame compute budget doubles compared to what doc 06
estimated (16 depformer steps instead of 8). Realtime headroom is tighter;
we should be extra careful with `torch.compile`/CUDA-graphs on the depth
decoder.

### 6. Voice prompts are pre-encoded Mimi codes on disk.

`voices/NATF2.pt` is a `torch.load`-able file containing pre-encoded codec
tokens. NVIDIA's offline script concatenates these onto the Moshi-audio stream
before generation. We preserve this verbatim: our unified stage accepts
`voice_prompt_codes_cpu` in `additional_information` and prepends it to the
audio cache during prefill.

## Risks that worsened

- **R1 (depth-decoder API mismatch)** — no longer a risk because we control
  the code via vendoring. Deleted in practice.
- **R2 (per-frame Python overhead)** — **worsened**: 16 depformer steps/frame
  instead of 8. CUDA graphs or torch.compile for the inner loop moved from
  "nice-to-have" to "required for realtime".
- **New R9 — Vendored code drift.** `moshi_personaplex` is a moving target on
  NVIDIA's GitHub. We freeze a commit hash in `NOTICE.txt` and manually
  re-vet on upgrade.
- **New R10 — Orin Nano weight memory.** 7B at bf16 is ~14 GB; the Orin Nano
  8 GB board cannot hold that. Int4 AWQ gets us to ~3.5 GB. This was already
  on the quant-tier plan but is now strictly required for v1 to reach the
  robot at all, not a nice-to-have.

## Phase 1 validation evidence (dgxe smoke test)

After wiring `_moshi/__init__.py` as a lazy thin shim over the installed
`moshi` package, we ran two end-to-end smoke tests on dgxe against the
real `nvidia/personaplex-7b-v1` checkpoint cached at
`~/.cache/huggingface/hub/models--nvidia--personaplex-7b-v1/snapshots/
fdaf4090a61cb315c138a1faee287ffd6c716309/`.

**`_moshi.build_mimi_codec`** against `tokenizer-e351c8d8-checkpoint125.safetensors`:

```
MimiModel class: moshi.models.compression.MimiModel
sample_rate: 24000
frame_rate: 12.5
num_codebooks (after set): 8
decoded waveform shape: (1, 1, 9600) dtype: torch.float32
```

5 synthetic frames × (24000 / 12.5) = 9600 samples exactly, confirming
(a) `get_mimi` factory wiring is correct, (b) `set_num_codebooks(8)` is
applied, (c) `MimiModel.decode([B, K, T]) → [B, C, T_samples]` matches
our reshape + flatten contract in `stage_input_processors/personaplex.py`.

**`_moshi.build_lm_model`** against `model.safetensors`:

```
build_lm_model: 1.7s     (meta device + lazy load_state_dict(assign=True))
LMModel class: moshi.models.lm.LMModel
dim: 4096 n_q: 16 dep_q: 16 num_codebooks: 17
len(emb): 16
len(depformer_in): 16
len(depformer_emb): 15
len(linears): 16
num parameters: 8,371,408,896   (~8.37 B)
```

Every structural assertion from `PersonaPlexLMKwargs` reproduces exactly,
including the subtle `len(depformer_emb) == dep_q - 1 == 15` detail that
drives the `depformer_emb.` prefix-count expectation in
`test_kyutai_prefix_routing_covers_all_observed_prefixes`. The two weight
patches inside `get_moshi_lm` (depformer self_attn shape expand + copy
`0..7 → 8..15`) apply cleanly with `copy_missing_weights=True`.

This is the evidence Phase 1 is on the right track. The next failure mode
is wiring the per-frame `forward_embeddings` + 16-step `forward_depformer`
loop into `personaplex_unified.forward()`; the model + codec bring-up
itself is no longer a risk.

## Next concrete steps (in execution order)

1. ✅ **Done.** Thin-shim `_moshi/__init__.py` over installed `moshi`
   package (commit `045bf967`).
2. ✅ **Done.** `configuration_personaplex.py` with hardcoded defaults
   validated against the real checkpoint above.
3. ✅ **Done.** `personaplex_unified.py` + `personaplex_mimi_decoder.py`
   skeletons + registry entry.
4. ✅ **Done.** `stage_input_processors/personaplex.py` + stage YAML.
5. **Next.** Wire `LMModel.forward_embeddings` into
   `PersonaPlexUnifiedForConditionalGeneration.forward()` prefill path
   (Helium main transformer only, no depformer loop yet). Target: get a
   bf16 hidden-state tensor out for a synthetic `[B, 17, T]` code input
   and diff against NVIDIA's offline example on the same input.
6. Wire the 16-step `forward_depformer(cb_index, sequence, transformer_out)`
   loop and emit `multimodal_outputs["moshi_audio_codes"]` on the
   Moshi-audio half (rows `[0..7]`).
7. Stand up a vllm-omni dev venv on dgxe (aarch64 CUDA 12/13, currently
   blocked on building `vllm` from source — no prebuilt aarch64 wheel for
   0.19.0). Run the tiny-config skeleton pytest end-to-end.
8. Write `design/personaplex/scripts/sanity_personaplex_nvidia.py` —
   reference script that loads the checkpoint via NVIDIA's offline example
   and dumps a reference WAV for a fixed seed, used as the parity target
   for step 9.
9. Parity-test our stage 0 + stage 1 end-to-end against that reference WAV
   for a fixed seed, diffing the intermediate codec-code stream at the
   stage 0 → stage 1 boundary.
10. **Phase 2.** Freeze the upstream commit hash in `_moshi/NOTICE.txt`,
    vendor the file closure listed there, apply the four classes of
    modifications, and flip `_moshi/__init__.py` to import from the
    local copies. Gate: Orin Nano deployment prep.
