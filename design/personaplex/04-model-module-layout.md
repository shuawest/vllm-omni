# 04 — Model module layout

> **⚠ Corrections (2026-04) — see [`12-dgxe-findings.md`](12-dgxe-findings.md).**
> The file split below is still correct. What changed:
>
> - Add `_moshi/` subpackage — vendored copy of NVIDIA's
>   `moshi_personaplex` sources (lm.py, loaders.py, compression.py, …),
>   stripped of CUDA-graph wrappers and with a `NOTICE.txt` recording the
>   upstream commit hash. The unified stage and the Mimi stage both import
>   from `_moshi` rather than from `transformers`.
> - `configuration_personaplex.py` is a **hardcoded dataclass**, not an
>   adapter around `transformers.MoshiConfig`. PersonaPlex's `config.json`
>   has only `{"model_type": "personaplex", "version": "7b-v1"}`, so the
>   architecture numbers live in code, not in the HF config.
> - `hf_to_vllm_mapper = WeightsMapper(...)` in `personaplex_unified.py` is
>   replaced by a Kyutai-prefix routing table — see doc 12 §"Weight
>   loading". `AutoWeightsLoader` is no longer used for stage 0.
> - `PersonaPlexMimiDecoder.load_weights` does **not** consume the main
>   `load_weights` iterator. Mimi weights live in a separate
>   `tokenizer-*.safetensors`; stage 1 opens it directly via
>   `safetensors.torch.load_file`.
> - Registry alias `"MoshiForConditionalGeneration" → PersonaPlex` is
>   dropped — stock Kyutai Moshi is a different checkpoint shape (`dep_q=8`)
>   and needs its own wrapper if anyone ever wants it.
>
> Rest of this doc kept as original intent.

## Directory structure

```
vllm_omni/model_executor/models/personaplex/
├── __init__.py                     # Exports the public model classes.
├── personaplex.py                  # Top-level unified wrapper (thin dispatcher).
├── personaplex_unified.py          # Helium + depth decoder AR stage.
├── personaplex_mimi_decoder.py     # Mimi generation stage.
└── configuration_personaplex.py    # Thin adapter around transformers.MoshiConfig.
```

Rationale for four files instead of one:

- Matches the idiomatic layout in `vllm_omni/model_executor/models/qwen3_omni/`,
  where the top-level `qwen3_omni.py` is a small dispatcher and the actual
  implementations live in `qwen3_omni_moe_thinker.py` /
  `qwen3_omni_moe_talker.py` / `qwen3_omni_code2wav.py`.
- Keeps each stage file at a manageable size and lets reviewers check each stage
  independently.
- Lets us alias multiple architecture names (`PersonaPlexUnifiedForConditionalGeneration`,
  `PersonaPlexMimiDecoder`, and eventually `MoshiForConditionalGeneration`) to
  the right file via the registry.

## File-by-file intent

### `configuration_personaplex.py`

- Re-exports `transformers.MoshiConfig` under the name `PersonaPlexConfig` for
  symmetry with the rest of vLLM-Omni's model modules (compare
  `mimo_audio/config_mimo_audio.py`).
- Adds a single helper, `personaplex_stage_config(hf_cfg, stage)`, that slices
  the unified `MoshiConfig` into the shape that `vllm_config.with_hf_config(...)`
  expects. For the MVP two-stage pipeline the "stages" are `"unified"` and
  `"mimi_decoder"`.

### `personaplex_unified.py`

This is the heart of the implementation. Skeleton:

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PersonaPlex unified AR stage: Helium main decoder + depth decoder."""

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
from transformers import MoshiConfig
from transformers.models.moshi.modeling_moshi import MoshiDepthDecoder
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors

from vllm_omni.model_executor.models.output_templates import OmniOutput

logger = init_logger(__name__)


class PersonaPlexUnifiedForConditionalGeneration(nn.Module, SupportsPP):
    """Helium (main decoder) + Moshi depth decoder as one vLLM-Omni AR stage.

    The outer autoregressive loop is driven by vLLM (one step = one Moshi
    frame, i.e. 80 ms). Inside each step's ``forward()`` we:

    1. Run Helium on the step's inputs_embeds and get the last hidden state
       (``temporal_context``) plus text logits.
    2. Sample a text token from the text logits (via the outer sampler).
    3. Run the depth decoder for ``dep_q`` steps to emit one row of audio
       codebook IDs.
    4. Assemble next-step inputs_embeds by embedding (text_token, audio_codes,
       zero user_codes) and concatenating.
    5. Expose the accumulated audio codes via ``OmniOutput.multimodal_outputs``
       so stage 1 (Mimi decoder) can pick them up.
    """

    hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={
        "model.decoder.": "main_decoder.",       # Helium
        "model.depth_decoder.": "depth_decoder.",
        "model.embed_tokens.": "main_decoder.embed_tokens.",
        "lm_head.": "main_decoder.lm_head.",
        # audio_embeds.{i}.weight, audio_heads.{i}.weight, etc. stay under depth_decoder
    })

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.have_multimodal_outputs = True
        config: MoshiConfig = vllm_config.model_config.hf_config

        # Main decoder — registered via vLLM's normal path so it gets paged KV,
        # fused ops, and sampler hooks for free.
        self.main_decoder = init_vllm_registered_model(
            vllm_config=vllm_config.with_hf_config(
                config.get_text_config(),
                architectures=["MoshiForCausalLM"],
            ),
            prefix=maybe_prefix(prefix, "main_decoder"),
            hf_config=config.get_text_config(),
            architectures=["MoshiForCausalLM"],
        )

        # Depth decoder — runs outside vLLM's KV cache. Small enough (d=1024,
        # 6 layers) that keeping it in plain HF code is fine.
        self.depth_decoder = MoshiDepthDecoder(config.depth_decoder_config)

        # Audio embedding tables for the per-codebook feedback path.
        # Moshi has dep_q audio embedding tables on the MAIN decoder side too —
        # we borrow them from the transformers reference implementation.
        self.dep_q = config.num_codebooks  # HF calls this num_codebooks.
        self.audio_embed = nn.ModuleList([
            nn.Embedding(config.audio_vocab_size, config.hidden_size)
            for _ in range(self.dep_q)
        ])
        self.user_audio_embed = nn.ModuleList([
            nn.Embedding(config.audio_vocab_size, config.hidden_size)
            for _ in range(self.dep_q)
        ])

        # State carried across frames for a single request. vLLM-Omni's
        # ``additional_information`` mechanism is how this survives between
        # execute_model calls — see ``OmniGPUModelRunner`` in the AR docs.
        self._last_audio_codes: torch.Tensor | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> OmniOutput:
        # See design/personaplex/06-inputs-outputs.md for the exact flow.
        ...

    def compute_logits(self, hidden_states, sampling_metadata):
        return self.main_decoder.compute_logits(hidden_states, sampling_metadata)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self, mapper=self.hf_to_vllm_mapper)
        return loader.load_weights(weights)
```

Notes:

- `init_vllm_registered_model` with `architectures=["MoshiForCausalLM"]`
  requires that `MoshiForCausalLM` be registered in vLLM core. If it isn't yet
  (need to verify on the vLLM version pinned by the current vllm-omni), we fall
  back to subclassing `MoshiForCausalLM` directly and skipping
  `init_vllm_registered_model`, the way Fish Speech does in
  `fish_speech_slow_ar.py`. This is one of the open questions in
  [`09-risks-and-open-questions.md`](09-risks-and-open-questions.md).
- The outer vLLM sampler samples the text token (one per step). The inner audio
  tokens are sampled *inside* `forward()` with Kyutai's audio sampling params,
  so we do not emit audio logits to the outer sampler. The vLLM sampler sees
  one text token per step, which is exactly its expected shape.

### `personaplex_mimi_decoder.py`

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PersonaPlex Mimi decoder stage: codec codes -> 24 kHz waveform."""

import torch
import torch.nn as nn
from transformers import MimiModel
from vllm.config import VllmConfig
from vllm.logger import init_logger

from vllm_omni.model_executor.models.output_templates import OmniOutput

logger = init_logger(__name__)


class PersonaPlexMimiDecoder(nn.Module):
    """Wraps ``transformers.MimiModel.decode`` as a vLLM-Omni generation stage."""

    have_multimodal_outputs = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        # Mimi's config is stored under the same top-level MoshiConfig.
        mimi_config = vllm_config.model_config.hf_config.audio_encoder_config
        self.mimi = MimiModel(mimi_config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        **kwargs,
    ) -> OmniOutput:
        # input_ids holds flat [T * dep_q] codec tokens.
        additional = kwargs.get("runtime_additional_information") or {}
        dep_q = int(additional.get("dep_q", 8))
        num_frames = input_ids.numel() // dep_q

        codes = (
            input_ids.to(torch.long)
            .view(num_frames, dep_q)
            .transpose(0, 1)        # [dep_q, T]
            .unsqueeze(0)           # [1, dep_q, T] — batch of 1
        )

        with torch.inference_mode():
            audio = self.mimi.decode(codes).audio_values  # [1, 1, samples]

        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={"audio": audio.squeeze(0).squeeze(0).cpu()},
        )

    def load_weights(self, weights):
        # Mimi weights are stored under "audio_encoder." in the Moshi checkpoint.
        prefix_strip = "audio_encoder."
        mapped = (
            (k[len(prefix_strip):], v) if k.startswith(prefix_strip) else (k, v)
            for k, v in weights
        )
        return self.mimi.load_state_dict(dict(mapped), strict=False)
```

### `personaplex.py` (dispatcher)

Tiny file whose only job is to import the right class based on `model_stage`,
exactly like `qwen3_omni.py` does. Most of Qwen3-Omni's ~1200-line file is
thinker/talker/code2wav orchestration; PersonaPlex's dispatcher will be much
smaller because the depth-decoder / main-decoder coupling is collapsed into the
unified stage.

```python
# personaplex.py
from vllm_omni.model_executor.models.personaplex.personaplex_unified import (
    PersonaPlexUnifiedForConditionalGeneration,
)
from vllm_omni.model_executor.models.personaplex.personaplex_mimi_decoder import (
    PersonaPlexMimiDecoder,
)

# These re-exports are what registry.py looks up by name.
__all__ = [
    "PersonaPlexUnifiedForConditionalGeneration",
    "PersonaPlexMimiDecoder",
]
```

### `__init__.py`

```python
from .personaplex import (
    PersonaPlexMimiDecoder,
    PersonaPlexUnifiedForConditionalGeneration,
)

__all__ = [
    "PersonaPlexUnifiedForConditionalGeneration",
    "PersonaPlexMimiDecoder",
]
```

## Registry entry

Append to `vllm_omni/model_executor/models/registry.py`:

```python
    ## PersonaPlex (Moshi architecture)
    "PersonaPlexUnifiedForConditionalGeneration": (
        "personaplex",
        "personaplex_unified",
        "PersonaPlexUnifiedForConditionalGeneration",
    ),
    "PersonaPlexMimiDecoder": (
        "personaplex",
        "personaplex_mimi_decoder",
        "PersonaPlexMimiDecoder",
    ),
    # Alias: PersonaPlex ships with the standard Moshi architecture. If the
    # HF config.json still says "MoshiForConditionalGeneration" we route it
    # through the same unified class so users don't need a special model arg.
    "MoshiForConditionalGeneration": (
        "personaplex",
        "personaplex_unified",
        "PersonaPlexUnifiedForConditionalGeneration",
    ),
```

## Line-count budget (informational)

Working estimate before we write code:

| File                            | Target LOC |
| ------------------------------- | ---------- |
| `personaplex.py`                | ~30        |
| `personaplex_unified.py`        | ~450       |
| `personaplex_mimi_decoder.py`   | ~100       |
| `configuration_personaplex.py`  | ~40        |
| `stage_input_processors/personaplex.py` | ~80 |
| `stage_configs/personaplex.yaml` | ~60       |
| `tests/e2e/offline_inference/test_personaplex.py` | ~120 |
| `examples/offline_inference/personaplex/end2end.py` | ~150 |
| Total                           | ~1030      |

For comparison the Qwen3-TTS PR was ~9600 lines, but most of that was bundled
tokenizer code. The Moshi/Mimi tokenizer is already in `transformers`, so we
avoid the bulk.
