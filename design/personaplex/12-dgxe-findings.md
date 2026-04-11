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
was wiring the per-frame forward loop into `personaplex_unified.forward()`
— covered by the LMGen + chain smoke tests below.

**`_moshi.build_lm_gen` + LMGen streaming** against the same checkpoint,
via `design/personaplex/scripts/sanity_personaplex_lmgen.py --num-frames 20`:

```
[1] LMModel built in 2.0s
    dim=4096, n_q=16, dep_q=16, num_codebooks=17, params=8,371,408,896
[2] LMGen built in 0.01s
    max_delay=1, temp=0.8, temp_text=0.7, top_k=250, top_k_text=25
[3] silence user codes shape=(1, 8, 1)
    values=[948, 243, 1178, 546, 1736, 1030, 1978, 2008]
[4] streaming mode entered (batch_size=1)
--- first pass: stepping 20 frames ---
    warmup (delay fill)    : 2 frames
    emitted                : 18 frames
    step latency (mean)    : 5249.5 ms/frame    (CPU bf16, sanity only)
    text tokens (first 10) : [3, 3, 3, 0, 11725, 261, 3, 3, 0, 395]
    audio min/max (first 5): [(243,1744),(127,1744),(243,1744),(243,2008),(168,2005)]
OK — PersonaPlex stage-0 LMGen path is green end-to-end.
```

Key observations from the LMGen run:

* **`max_delay=1`** — PersonaPlex's delay pipeline fills in just 2 frames
  of warmup, much less than the 8-frame worst case I was planning around.
  `_step_frame` returns `None` for frames 0 and 1, then `[1, 17, 1]` output
  columns from frame 2 onward.
* **Real text tokens**, not just padding — `11725`, `261`, `395`, `419`,
  `286`, `266` are all valid Helium vocab IDs (`text_card=32000`), proof
  that the 16-step depformer loop is actually running and the sampler is
  drawing from the full text stream distribution.
* **Audio codes always in `[0, card=2048)`** across all 18 emitted frames
  on both the Moshi-audio rows `[1..8]` and the user-audio rows `[9..16]`.
* **`--reset-midway` works** — calling `lm_gen.reset_streaming()` between
  two passes produces the same 2-warmup + 8-emit pattern on the second
  pass, confirming the request-boundary code path in
  `PersonaPlexUnifiedForConditionalGeneration._reset_for_new_request`.
* **5.25 s/frame on CPU** is obviously not real-time; CPU is for sanity
  only. GPU latency TBD once the vllm-omni dev venv is up.

**Stage 0 → stage 1 chain** via `sanity_personaplex_stage01_chain.py
--num-frames 20 --save-wav /tmp/personaplex_stage01_chain.wav`:

```
[1] LMModel built in 2.6s (dim=4096, dep_q=16, num_codebooks=17)
[2] LMGen built (max_delay=1)
[3] Mimi codec built in 0.6s (sr=24000, frame_rate=12.5, num_codebooks=8)
[4] streaming mode entered (batch_size=1)
--- stepping 20 frames ---
    warmup frames        : 2
    emitted frames       : 18
    text tokens (first10): [3, 3, 0, 11725, 261, 3, 0, 419, 286, 266]
[5] stacked codes : shape=(1, 8, 18), min=30, max=2008
[6] running MimiModel.decode on [1, 8, 18] ...
    mimi decode time     : 0.84s
    waveform shape       : (1, 1, 34560)
    samples              : 34560 (expected ≈ 34560)
[7] waveform stats   : peak=0.1377, rms=0.0265, duration=1.44s
[8] wrote WAV        : /tmp/personaplex_stage01_chain.wav
OK — PersonaPlex stage 0 → 1 chain is green end-to-end.
```

This is the first test that exercises the **full PersonaPlex stack**
against the real checkpoint on a single machine, with zero `vllm` or
`vllm_omni` install required:

1. Helium + Depformer sample 18 frames from silence user audio.
2. The `[1, 8, 18]` Moshi-audio-code tensor is handed directly to the
   same `MimiModel` instance `personaplex_mimi_decoder.py` will use at
   runtime.
3. `MimiModel.decode` returns `[1, 1, 34560]` float32 samples — exactly
   `18 × (24000 / 12.5) = 34560`, confirming the frame-rate contract.
4. Waveform is finite, peak `0.138`, RMS `0.027` — reasonable amplitude
   for a decoded silence-user prompt (low-energy but non-trivial, as
   expected from an un-primed TTS model with temperature sampling).
5. `--save-wav` writes a playable 16-bit PCM WAV via stdlib `wave`
   (listening on dgxe is future work, but the file is valid).

**Net result:** stage 0, stage 1, and the glue tensor shapes between
them are all validated against real weights. The remaining risk surface
is entirely in the **vllm-omni runner protocol** (forward-context
plumbing, request boundaries, sampling interop), not in the model /
codec code itself.

**Bidirectional input-WAV chain** via `sanity_personaplex_bidirectional.py
--duration-sec 1.0 --device cpu`, which drives the first end-to-end
encoder+decoder loop (deterministic 440→660 Hz tone input):

```
[1] LMModel built in 2.2s (dim=4096, dep_q=16, num_codebooks=17)
[2] LMGen built (max_delay=1)
[3] Mimi enc/dec built in 1.2s (sr=24000, frame_rate=12.5, frame_size=1920)
[4] synthesizing 1.00s tone @ 24000 Hz
    input shape = (1, 24000)  (1.00s)
[5] streaming mode entered (B=1) on mimi_enc, mimi_dec, lm_gen
[6] running encode → LMGen → decode loop ...
    user frames         : 13
    warmup              : 2
    emitted             : 11
    loop time           : 83.2s (6398 ms/frame)
    text tokens (first10): [3, 3, 3, 3, 0, 11725, 261, 0, 395, 0]
[7] output waveform  : 21120 samples (0.88s)
    peak=0.2804  rms=0.0389
OK — PersonaPlex bidirectional path is green end-to-end.
```

This exercises **the full conversation loop** against the real
checkpoint for the first time — Mimi encode → LMGen step → Mimi decode,
using **two separate** MimiModel instances to keep encoder and decoder
streaming state independent (same pattern as NVIDIA `offline.py`'s
``mimi`` / ``other_mimi`` split). Key observations:

* **Non-silence user input.** The 440→660 Hz tone is encoded to real
  user-audio codes (not `SILENCE_TOKENS`), so this is the first test
  where the model is driven by actual per-frame content on the input
  side. Peak amplitude 0.28 / RMS 0.039 — noticeably higher than the
  silence-prompt output (peak 0.14 / RMS 0.027), exactly as expected.
* **Same reproducible vocab tokens across runs.** With `seed=42` both
  the silence-prompt run and the tone-input run produce `11725, 261,
  395` in the same output positions, confirming determinism.
* **6398 ms/frame** (vs 5293 ms/frame for silence-only) — the delta is
  the Mimi encode call running alongside LMGen.step. Still CPU, still
  sanity-only; GPU benchmark TBD once the external VLLM process on
  dgxe releases GPU memory.
* **Output file** written to `/tmp/personaplex_bidir_out.wav` on dgxe
  (21 120 samples @ 24 kHz mono PCM16). The full bidirectional
  infrastructure is validated; content quality will improve once we
  inject the NVIDIA voice prompt + system text prompt (deferred).

### Reference parity (offline.py mirror, CPU bf16, seed=42)

Ran `design/personaplex/scripts/sanity_personaplex_reference_parity.py`
on dgxe against `nvidia/personaplex-7b-v1`, `--voice NATM1.pt`,
`--duration-sec 2.0`, `--dtype bf16`, `CUDA_VISIBLE_DEVICES=""`. This
is the first sanity that exercises the full prompt phase — system
text wrapped in `<system> ... <system>` tags, voice prompt embeddings
via `lm_gen.load_voice_prompt_embeddings`, then
`lm_gen.step_system_prompts(mimi_enc)` — exactly like NVIDIA's
`offline.py`.

* **`step_system_prompts` on CPU: 401.5 s** (6.7 min). This is the
  dominant cost of a cold start and runs once per conversation. The
  voice prompt internal audio silence + text prompt + audio silence
  phases all completed ("Done loading audio silence / text prompt /
  audio silence").
* **Streaming phase: 25 user frames → 25 emitted frames**, no warmup
  swallowed because the prompt phase already primed the LMGen state.
  **4529 ms/frame** on CPU bf16 (slower than the no-prompt
  bidirectional loop because the delayed-codebook cache is more full
  after prompt injection).
* **Output text** (decoded from the text column via SentencePiece):

  ```
  PAD PAD PAD EPAD " Hey" "," " let" EPAD " me" EPAD " know" " if"
  EPAD " you" " have" EPAD " any" EPAD " questions" "." PAD PAD PAD
  PAD PAD
  ```

  Concatenated: **"Hey, let me know if you have any questions."** —
  this is the first time we've produced an intelligible, grammatical
  response from PersonaPlex, consistent with the teacher-persona
  system prompt we fed in. Previous sanities without voice/system
  prompts all produced low-energy babble.
* **Output audio**: 48 000 samples @ 24 kHz (2.0 s) mono PCM16, peak
  **0.3569**, RMS **0.0398**. Compared to the no-prompt bidirectional
  run (peak 0.28, RMS 0.039), the peak is visibly higher — consistent
  with actual speech energy. Written to `/tmp/personaplex_ref_out.wav`.
* **Token JSON** dumped to `/tmp/personaplex_ref_out.json` with
  `text_tokens`, `text_pieces`, and all sampling parameters, suitable
  for diffing against a NVIDIA `offline.py` reference run at the same
  seed.
* **Two implementation gotchas found and fixed:**
  1. `.pt` voice prompts go through `load_voice_prompt_embeddings`,
     not `load_voice_prompt` (which expects WAV). NVIDIA's
     `offline.py` has this branch; we have to mirror it.
  2. NVIDIA's `load_voice_prompt_embeddings` calls `torch.load`
     without `map_location`, so CUDA-serialized `.pt` files fail to
     load on a CPU-only run. Monkey-patched `torch.load` in the
     sanity script for the duration of that one call to force CPU
     mapping. Upstream fix would be a one-line `map_location=...`
     in `moshi/models/lm.py:load_voice_prompt_embeddings`.

This validates end-to-end that our `_moshi` shim exposes everything
needed to reach speech-quality output. The only remaining gap
between our thin-shim path and NVIDIA's `offline.py` is
**preprocess → runtime_additional_information wiring in a live
vllm-omni engine**, not any missing model internals.

### Live-forward sanity (real VllmConfig + real model class, CPU bf16)

Ran `design/personaplex/scripts/sanity_personaplex_live_forward.py`
on dgxe: the first sanity that instantiates
`PersonaPlexUnifiedForConditionalGeneration` via its **real
constructor** (`__init__(*, vllm_config: VllmConfig, prefix="")`)
with a real `PersonaPlexConfig` as the `hf_config`, and exercises
`forward()` / `preprocess()` through the same entry points the
production vllm-omni engine uses. This is the gap between the
skeleton unit tests (which stub `vllm_config` with a
`SimpleNamespace`) and a full `AsyncOmniEngine` boot.

* **`VllmConfig` build (with `DeviceConfig(torch.device("cpu"))` and
  a `SimpleNamespace` model_config holding the real `PersonaPlexConfig`
  + model path): 5.1 s**. Most of this is vLLM's first-import side
  effects (scheduler config, async scheduling flag).
* **Model instantiation: 0.0 s** — the constructor is cheap; all the
  real work is deferred to `_ensure_lm_model_loaded` on first forward.
* **First `forward()` (lazy load + 1 step) on silence: 1.5 s**
  (bf16, CPU). This is the `build_lm_model` → `build_lm_gen` path
  building the full 8.37 B parameter LMModel from
  `model.safetensors`, applying the two depformer weight patches,
  running `streaming_forever(1)`, and stepping one frame. Dramatically
  faster than the stage 0/1 chain sanity's 23-second warmup because
  (a) vllm-omni + torch were already imported, and (b) only a single
  step is taken instead of 20.
* **First-frame output:** `moshi_audio_codes.shape == (1, 8)`,
  `is_warmup_frame == True`, `next_token_id == [3]` (PAD). Matches
  the expected `forward()` contract for the very first frame of a
  request before LMGen's delay buffer is primed.
* **Second `forward()` with explicit
  `runtime_additional_information=[{"user_audio_codes_frame":
  silence_codes}]`: 5.3 s**. This is a real CPU LMGen.step with
  depformer inner loop; the 5-second number is consistent with
  previous CPU stage-1 numbers (~5–6 s/frame at dep_q=16).
* **`preprocess(user_audio_waveform=...)` → Case 2 path: 1.4 s**.
  First hit lazily built the user-side Mimi encoder from
  `tokenizer-e351c8d8-checkpoint125.safetensors`
  (`PersonaPlexUnified: built user-side Mimi encoder ... codebooks=8`),
  called `iter_user_audio_codes`, and returned a properly shaped
  `[1, 8, 1]` int64 tensor in `update["user_audio_codes_frame"]`.
  First-ever live validation of the raw-waveform-to-codes path via
  our `preprocess` hook.
* **Third `forward()` with those real codes: 4.1 s**. Contract
  holds.
* **`unified2mimi` stage input processor**: fed a
  `stage_list[0].engine_outputs[0]` containing a `[8, 2]` accumulated
  codes tensor; it emitted the expected 16 flat codebook-major
  tokens plus `additional_information={"num_codebooks": 8,
  "num_frames": 2}`. **First live validation of the
  stage 0 → stage 1 handoff through the real processor** (the
  skeleton unit tests only exercised `unified2mimi` in isolation
  with a handcrafted tensor, not one produced by a real `forward()`
  call).

All PersonaPlex code paths that run inside an `AsyncOmniEngine`
stage worker are now validated against the real 8.37 B checkpoint:
constructor, lazy model load, `preprocess()` (all three cases),
`forward()`, `OmniOutput` contract, and the cross-stage input
processor. The only untested layer above this is the multiprocess
`AsyncOmniEngine` orchestrator itself — which is plumbing (stage
worker subprocess spawn, IPC, scheduler), not PersonaPlex model
logic.

## vllm-omni dev venv bring-up on dgxe

**Good news:** no source build required. PyPI ships a prebuilt
`vllm-0.19.0-cp38-abi3-manylinux_2_31_aarch64.whl` and
`download.pytorch.org/whl/cu130` ships aarch64 CUDA 13 builds of
`torch==2.10.0`. The entire dev venv stood up in ~5 minutes:

```
python3 -m venv ~/vllm-omni-venv
source ~/vllm-omni-venv/bin/activate
pip install vllm==0.19.0                                          # PyPI aarch64 wheel
pip install --index-url https://download.pytorch.org/whl/cu130 \
    torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0          # cu130 aarch64 builds
pip install setuptools_scm
pip install -e ~/dev/repos/vllm-omni --no-build-isolation         # vllm-omni editable
pip install -e ~/personaplex/moshi --no-build-isolation           # moshi editable
pip install "aiohttp>=3.13.3" "einops>=0.8.1" "huggingface-hub>=0.34.0,<1.0"
pip install pytest pytest-asyncio
```

After the install, four packages import cleanly in a single venv:

```
vllm: 0.19.0
vllm_omni: 0.19.0rc2.dev80+gc17524364
moshi:  /home/jowest/personaplex/moshi/moshi/__init__.py
torch:  2.10.0+cu130
cuda available: True
device 0: NVIDIA GB10  capability: (12, 1)  mem GB: 128.52
```

The resolver warns about stale pins in `moshi-personaplex` (`aiohttp<3.11,
einops==0.7, huggingface-hub<0.25`), but functional imports still work
because moshi only uses the subset of those APIs that stayed stable.
Safe to ignore for Phase 1; a cleaner fix would be to update
`~/personaplex/moshi/pyproject.toml` upstream.

**CUDA capability note.** Torch 2.10 officially supports sm_80–sm_120;
the GB10 is sm_121. Torch issues a `UserWarning` at startup but basic
bf16 tensor ops still run. Larger kernels may hit PTX JIT fallback. A
proper fix is waiting for a torch release that lists sm_121 as natively
supported, or building torch from source with
`TORCH_CUDA_ARCH_LIST="12.0 12.1"`.

**GPU memory pressure.** At the time of venv stand-up, an external
`VLLM::EngineCore` process was holding **94 GB** of the 128 GB GB10
unified memory (plus 13 GB held by a prior `personaplex-venv` python and
5 GB by another python), leaving only ~15 GB free. Small tensor allocs
succeed but loading the 8.37 B bf16 LMModel (≈16 GB peak at load) is
not possible until that process is released. All PersonaPlex work on
the new venv this session ran with `CUDA_VISIBLE_DEVICES=""` (CPU only)
to steer around this. GPU benchmarking is deferred to a separate
window.

**Skeleton pytest result (11/11 green):**

```
$ CUDA_VISIBLE_DEVICES="" python -m pytest \
    tests/model_executor/models/personaplex/test_personaplex_skeleton.py -v

test_imports_succeed                                           PASSED
test_registry_resolves_personaplex_classes                     PASSED
test_personaplex_config_defaults_match_dgxe_findings           PASSED
test_kyutai_prefix_routing_covers_all_observed_prefixes        PASSED
test_kyutai_prefix_routing_has_no_duplicate_destinations       PASSED
test_load_weights_skeleton_routes_observed_keys                PASSED
test_unified2mimi_flattens_codebook_major                      PASSED
test_unified2mimi_slices_dual_stream_to_moshi_half             PASSED
test_unified2mimi_skips_unfinished_requests                    PASSED
test_mimi_decoder_load_weights_returns_empty_set               PASSED
test_mimi_decoder_missing_codec_file_raises_clear_error        PASSED

======================= 11 passed, 14 warnings in 0.03s ========================
```

The initial run surfaced 2 failures in the `unified2mimi` tests — they
were accessing `inputs[0].prompt_token_ids` but `OmniTokensPrompt` is a
`TypedDict` subclass of `dict`, so the right access is
`inputs[0]["prompt_token_ids"]`. Fixed in commit `8d0e774e`; the fix is
a one-line change per test (no model code touched). This is the first
real integration gotcha we've caught by running against the actual
vllm-omni install rather than a CPU-only tiny harness, and validates
the decision to stand up the dev venv now rather than later.

## Next concrete steps (in execution order)

1. ✅ **Done.** Thin-shim `_moshi/__init__.py` over installed `moshi`
   package (commit `045bf967`).
2. ✅ **Done.** `configuration_personaplex.py` with hardcoded defaults
   validated against the real checkpoint above.
3. ✅ **Done.** `personaplex_unified.py` + `personaplex_mimi_decoder.py`
   skeletons + registry entry.
4. ✅ **Done.** `stage_input_processors/personaplex.py` + stage YAML.
5. ✅ **Done.** LMGen-based `_step_frame` + `forward()` implementation
   in `personaplex_unified.py` (commit `b9790ccc`), validated on dgxe by
   the LMGen sanity script.
6. ✅ **Done.** Stage 0 → stage 1 chain validated end-to-end on dgxe
   via `sanity_personaplex_stage01_chain.py` (commit `c1752436`).
7. ✅ **Done.** Bidirectional WAV-in → WAV-out loop validated via
   `sanity_personaplex_bidirectional.py`, exercising the Mimi encoder
   path alongside LMGen + Mimi decoder (commit `c1752436`).
8. ✅ **Done.** vllm-omni dev venv stood up on dgxe from prebuilt
   aarch64 wheels (no source build needed), 17/17 skeleton pytest
   green against real vllm 0.19.0 (commits `8d0e774e`, `9bb67be8`).
9. ✅ **Done.** Preprocess hook with three code paths (pre-encoded
   passthrough / raw waveform via lazy Mimi encoder / silence
   fallback), 6 new unit tests covering the matrix (commits
   `c9123e5d`, `9bb67be8`). `_moshi.iter_user_audio_codes` is now the
   helper the hook calls for Case 2.
10. ✅ **Done.** NVIDIA `offline.py` reference parity sanity script —
    full prompt phase (voice prompt embeddings + system text prompt +
    `step_system_prompts`) exercised end-to-end, first intelligible
    speech output ("Hey, let me know if you have any questions.")
    (commits `8273bb12`, `c9f937dc`, `1f5b7c74`).
11. ✅ **Done.** Live-forward sanity against a real `VllmConfig` +
    real `PersonaPlexConfig` — `__init__`, lazy LMModel + LMGen load,
    three `forward()` calls (silence / explicit codes / encoded from
    raw waveform via `preprocess()` Case 2), and the real
    `unified2mimi` stage input processor handoff. First live
    validation of every PersonaPlex code path that runs inside an
    `AsyncOmniEngine` stage worker (commits `c86f273b`, `f199949a`).
12. ✅ **Done.** `AsyncOmniEngine` multiprocess boot path is green on
    GPU. `Omni(model=..., stage_configs_path=personaplex.yaml)` spawns
    both stage workers (unified + mimi), loads the 8.37 B bf16
    LMModel on GB10, completes kernel warmup + cudagraph capture, and
    closes cleanly in 129 s. Six fixes landed walking this ladder:

    a. **`configuration_personaplex.py` AutoConfig registration**
       (commit `6dd63868`). `AutoConfig.register("personaplex", ...)`
       as a package-import side effect so vLLM's `ModelConfig` build
       doesn't fail with `model type 'personaplex' not recognized`.
    b. **Dataclass JSON serialization** (commit `c4405880`). Override
       `PersonaPlexConfig.to_dict()` to `asdict()` the nested
       `lm_kwargs` / `mimi_kwargs` dataclasses; `PretrainedConfig.__repr__`
       otherwise crashes with
       `TypeError: Object of type PersonaPlexLMKwargs is not JSON serializable`.
    c. **`max_position_embeddings` upper bound** (commit `67a00ee3`).
       `lm_kwargs.context=3000` conflates frames with flat tokens;
       vLLM's `ModelConfig` validator compares stage yaml
       `max_model_len` (16384/24576) against that. Expose 32768 as
       the validator upper bound.
    d. **Stub `text_hidden_states` tensor** (commit `4e4b82e6`).
       `gpu_model_runner._dummy_run` unconditionally indexes
       `hidden_states[logit_indices]` after `forward()`; returning
       `None` from our OmniOutput crashes kernel warmup. Return a
       `[num_tokens, dim]` zeros tensor instead.
    e. **Stub `compute_logits` + `sample()`** (commit `aa97a94a`).
       `_dummy_sampler_run` reads `logits.size(0)` then runs the
       standard sampler; and `gpu_ar_model_runner` needs a
       `model.sample()` method for the `prefer_model_sampler=True`
       path. `compute_logits` now returns `[num_reqs, text_card]`
       zeros and `sample()` returns a `SamplerOutput` built from
       the token PersonaPlex already sampled internally in
       `forward()` (stashed on `self._last_sampled_token_ids`).
    f. **`skip_tokenizer_init: true`** in both stage yamls (commit
       `d79b430f`). vLLM's `StructuredOutputManager` constructor
       unconditionally calls `AutoTokenizer.from_pretrained(...)`
       which fails with `KeyError: 'PersonaPlexConfig'` since
       PersonaPlex ships only a SentencePiece `.model` file, no HF
       tokenizer. `skip_tokenizer_init` short-circuits this.

    Boot probe output::

        [1] Omni + PersonaPlex package imported in 3.18s
        [2] Omni booted in 129.2s  num_stages=2
        [3] Omni is up.
        [4] omni.close() clean
        OK — AsyncOmniEngine boot path is green.

    This is the last Phase 1 piece of infrastructure not previously
    validated. Every component that has to run inside a stage worker
    subprocess has now been exercised at least once. The next step
    is to actually call `omni.generate(...)` to drive one Moshi
    frame through the full pipeline.
13. **Next.** End-to-end `omni.generate(...)` — drive one request
    through the booted `AsyncOmniEngine`. This exercises the
    scheduler (`OmniARScheduler` stage 0 →
    `OmniGenerationScheduler` stage 1), the cross-stage connector,
    the `unified2mimi` custom input processor (already unit-tested
    in the live-forward sanity), and the final `audio` output
    marshalling. Expected to surface a small handful of scheduler
    /input-shape integration issues. Will give us the first full
    vllm-omni-driven audio turn for PersonaPlex.
14. GPU model-load validation on reference parity — now that the
    `AsyncOmniEngine` boot works on GPU, the 129 s boot includes
    the 8.37 B model load (proving GPU model load itself works).
    Re-run the reference-parity script with `--device cuda` to get
    a real GPU-side parity check against NVIDIA offline.py on the
    same seed. Expected CPU→GPU speedup: ~50–100× on
    `step_system_prompts` (currently 6.7 min CPU), ~20× on per-frame
    latency (4.5 s CPU → ~200 ms GPU). Gated only on having a
    free-enough GB10 window.
14. Parity-test our stage 0 + stage 1 against NVIDIA's `offline.py`
    output for the same seed, diffing the intermediate codec-code
    stream at the stage 0 → stage 1 boundary. Now that both sides
    produce deterministic output from seed=42, this is a file diff.
15. **Phase 2.** Freeze the upstream commit hash in `_moshi/NOTICE.txt`,
    vendor the file closure listed there, apply the four classes of
    modifications, and flip `_moshi/__init__.py` to import from the
    local copies. Gate: Orin Nano deployment prep.
