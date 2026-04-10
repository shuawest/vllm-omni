"""PersonaPlex -- Unified AR stage (Stage 0).

Collapses Helium (main decoder, 7B) and the Depformer (depth decoder) into a
single vLLM-Omni AR stage, matching the "Option A" decision in
``design/personaplex/02-vllm-omni-mapping.md``.

Each ``forward()`` call corresponds to **one Moshi frame** (80 ms):

1. Read the per-frame text + audio embedding from the cache (prefill) or
   build it from the just-sampled text token + last audio codes (decode).
2. Run the 7B temporal transformer once on that frame's embedding.
3. Run the depth decoder's inner autoregressive loop for ``dep_q == 16``
   steps to emit one column of audio codebook IDs (8 Moshi + 8 user rows).
4. Write the Moshi-audio rows into ``OmniOutput.multimodal_outputs`` so that
   stage 1 (``PersonaPlexMimiDecoder``) can pick them up at end-of-turn.

**Status:** skeleton. The actual forward path depends on the vendored
``_moshi.lm.LMModel`` which has not yet been dropped in. See
``_moshi/NOTICE.txt`` and ``design/personaplex/12-dgxe-findings.md``.

Until the vendoring lands, calling ``forward()`` raises a clear
``NotImplementedError`` so CI can at least verify the registry entry, import
path, and ``configuration_personaplex.py`` typing.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models.utils import maybe_prefix
from vllm.sequence import IntermediateTensors

from vllm_omni.model_executor.models.output_templates import OmniOutput

from .configuration_personaplex import PersonaPlexConfig, PersonaPlexLMKwargs

logger = init_logger(__name__)


# Mapping from Kyutai/NVIDIA native checkpoint prefixes to the attribute
# names on ``PersonaPlexUnifiedForConditionalGeneration``. See
# ``design/personaplex/12-dgxe-findings.md`` §"Weight loading" for the
# authoritative inventory.
KYUTAI_PREFIX_ROUTING: dict[str, str] = {
    # Main temporal transformer ("Helium").
    "transformer.":        "main_decoder.transformer.",
    "text_emb.":           "main_decoder.text_emb.",
    "text_linear.":        "main_decoder.text_linear.",
    "out_norm.":           "main_decoder.out_norm.",
    "emb.":                "main_decoder.emb.",           # ModuleList, len=16
    # Depth decoder ("Depformer").
    "depformer.":          "depth_decoder.depformer.",
    "depformer_in.":       "depth_decoder.depformer_in.",
    "depformer_emb.":      "depth_decoder.depformer_emb.",
    "depformer_text_emb.": "depth_decoder.depformer_text_emb.",
    "linears.":            "depth_decoder.linears.",
}


class PersonaPlexUnifiedForConditionalGeneration(nn.Module):
    """Unified Helium + Depformer AR model for PersonaPlex."""

    # vLLM-Omni worker protocol flags ---------------------------------------
    have_multimodal_outputs = True
    input_modalities = "audio"
    has_preprocess = True          # embed user audio + voice prompt into the cache
    has_postprocess = False
    enable_update_additional_information = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.vllm_config = vllm_config

        hf_cfg = vllm_config.model_config.hf_config
        if not isinstance(hf_cfg, PersonaPlexConfig):
            # Allow a plain ``PretrainedConfig`` here so vLLM-Omni's CI harness
            # can instantiate us with a minimal config. The attributes we
            # care about still have to be present.
            lm_kwargs = PersonaPlexLMKwargs()
            logger.warning(
                "PersonaPlex: hf_config is %s, not PersonaPlexConfig; "
                "falling back to default LMKwargs (dim=%d, dep_q=%d).",
                type(hf_cfg).__name__, lm_kwargs.dim, lm_kwargs.dep_q,
            )
        else:
            lm_kwargs = hf_cfg.lm_kwargs
        self.lm_kwargs: PersonaPlexLMKwargs = lm_kwargs

        # Submodules are declared here so ``load_weights`` has destinations
        # to route into. They are instantiated as ``nn.Module`` placeholders
        # until the vendored ``_moshi.lm.LMModel`` lands; swapping to real
        # modules is a one-line change in a follow-up commit.
        self.main_decoder = nn.Module()
        self.main_decoder.transformer = nn.Module()
        self.main_decoder.text_emb = nn.Module()
        self.main_decoder.text_linear = nn.Module()
        self.main_decoder.out_norm = nn.Module()
        self.main_decoder.emb = nn.ModuleList()  # filled during load_weights

        self.depth_decoder = nn.Module()
        self.depth_decoder.depformer = nn.Module()
        self.depth_decoder.depformer_in = nn.ModuleList()
        self.depth_decoder.depformer_emb = nn.ModuleList()
        self.depth_decoder.depformer_text_emb = nn.Module()
        self.depth_decoder.linears = nn.ModuleList()

        # Per-request rolling state. vLLM-Omni hands us
        # ``runtime_additional_information`` each step; we stash frame buffers
        # keyed by request id here.
        self._frames_buffer: dict[str, torch.Tensor] = {}

        self._lm_model = None  # vendored LMModel instance, set on first forward
        self._prefix = prefix

    # -- Runner interface stubs ----------------------------------------------

    def preprocess(self, *args, **kwargs) -> Any:
        """Encode user-audio waveform into Mimi codes during prefill.

        PersonaPlex's unified stage needs the user's speech as pre-encoded
        Mimi codebook rows, not as a raw waveform. We do that here instead of
        in an input processor so the encode runs on the stage-0 GPU.

        **Status:** placeholder — forwards to the upstream preprocess without
        modification. The real implementation will:

        1. Pull ``multi_modal_data["audio"]`` from the prompt.
        2. Run ``self._lm_model.mimi_encoder.encode(waveform)`` to get
           ``[n_q, T_user]`` codes.
        3. Slice to the user-audio half (``[AUDIO_TOKENS_PER_STREAM:, :]``).
        4. Inject the result as ``additional_information["user_audio_codes"]``.
        """
        return None

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        runtime_additional_information: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> OmniOutput:
        """Run one frame through Helium + Depformer.

        Pseudocode (implemented once the vendored LMModel lands)::

            lm = self._lm_model  # vendored _moshi.lm.LMModel
            frame_input = self._read_cache_or_build_input(
                input_ids, runtime_additional_information)
            # frame_input: [B, num_codebooks == 17, 1]
            embed = lm.embed_codes(frame_input)                # [B, 1, dim]
            transformer_out, text_logits = lm.forward_embeddings(embed, positions)
            text_token = self._sample_text(text_logits)
            audio_tokens = []
            prev_token = text_token                            # cb 0 input
            for cb in range(self.lm_kwargs.dep_q):              # 16 steps
                logits_cb = lm.forward_depformer(cb, prev_token, transformer_out)
                token_cb = self._sample_audio(logits_cb)
                audio_tokens.append(token_cb)
                prev_token = token_cb
            audio_tokens = torch.stack(audio_tokens, dim=1)     # [B, 16]
            self._write_cache(text_token, audio_tokens, runtime_additional_information)
            # Expose only the Moshi-audio half to downstream stages.
            moshi_half = audio_tokens[:, : self.lm_kwargs.AUDIO_TOKENS_PER_STREAM]
            return OmniOutput(
                text_hidden_states=transformer_out,
                multimodal_outputs={"moshi_audio_codes": moshi_half},
            )
        """
        raise NotImplementedError(
            "PersonaPlexUnifiedForConditionalGeneration.forward: the vendored "
            "_moshi.lm.LMModel is not yet present. Drop the NVIDIA sources "
            "under vllm_omni/model_executor/models/personaplex/_moshi/ and "
            "follow design/personaplex/11-work-breakdown.md step 5a+9+11."
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor | OmniOutput,
        sampling_metadata: Any = None,
    ) -> torch.Tensor | None:
        # The unified stage samples text logits inside ``forward()`` so the
        # outer vLLM sampler has nothing to do. Return ``None`` to short-circuit.
        return None

    # -- Weight loading ------------------------------------------------------

    def _route_key(self, name: str) -> str | None:
        """Map a Kyutai/NVIDIA-native safetensors key to our attribute path.

        Returns ``None`` if the key does not belong to this stage (e.g. a
        Mimi codec key that leaked into the wrong iterator).
        """
        for src, dst in KYUTAI_PREFIX_ROUTING.items():
            if name.startswith(src):
                return dst + name[len(src):]
        return None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load from a Kyutai-native safetensors iterator.

        **Status:** partial. We accept the iterator, map keys via
        ``KYUTAI_PREFIX_ROUTING``, and simply tally them — actual assignment
        to ``self.main_decoder`` / ``self.depth_decoder`` parameters happens
        once the vendored ``_moshi`` module defines those parameters.
        """
        loaded: set[str] = set()
        unrouted: list[str] = []
        dropped: list[str] = []

        for name, _tensor in weights:
            routed = self._route_key(name)
            if routed is None:
                # Anything without a known prefix is probably a Mimi-encoder
                # key that leaked through. Log + drop.
                if name.startswith(("mimi.", "audio_encoder.", "tokenizer.")):
                    dropped.append(name)
                else:
                    unrouted.append(name)
                continue
            loaded.add(routed)

        if dropped:
            logger.info(
                "PersonaPlexUnified: dropped %d Mimi-side keys (handled by stage 1).",
                len(dropped),
            )
        if unrouted:
            logger.warning(
                "PersonaPlexUnified: %d unrouted keys (first 5): %s",
                len(unrouted),
                unrouted[:5],
            )
        logger.info(
            "PersonaPlexUnified: routed %d keys via KYUTAI_PREFIX_ROUTING (skeleton pass).",
            len(loaded),
        )
        return loaded


__all__ = [
    "PersonaPlexUnifiedForConditionalGeneration",
    "KYUTAI_PREFIX_ROUTING",
]
