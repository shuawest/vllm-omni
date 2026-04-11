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

**Status:** skeleton — Phase 1 thin-shim over NVIDIA's installed ``moshi``
package. ``_ensure_lm_model_loaded()`` constructs a real
``moshi.models.lm.LMModel`` via ``_moshi.build_lm_model``, which wraps
NVIDIA's ``get_moshi_lm`` factory (applying the two mandatory weight
patches). The frame-level ``forward()`` loop is still TBD; calling it today
raises a clear ``NotImplementedError`` so CI can at least verify the
registry entry, import path, and ``configuration_personaplex.py`` typing.

See ``_moshi/__init__.py``, ``_moshi/NOTICE.txt`` and
``design/personaplex/12-dgxe-findings.md`` §"Two-phase execution".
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
    # PersonaPlex runs its own text+audio sampling inside ``_step_frame``
    # (LMGen's internal temperature + top-k per stream). Tell the vllm-omni AR
    # runner to skip its built-in sampler.
    prefer_model_sampler = True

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

        self._lm_model = None  # real ``moshi.models.lm.LMModel`` set by _ensure_lm_model_loaded
        self._lm_gen = None    # NVIDIA ``LMGen`` wrapper that owns streaming state
        self._streaming_active = False  # True once streaming_forever(B) has been called
        self._frame_idx: int = 0        # Frames emitted for the current request
        self._prefix = prefix

    # -- Lazy real-model loader ----------------------------------------------

    def _locate_main_safetensors(self) -> str:
        """Find the main PersonaPlex ``model.safetensors`` file.

        NVIDIA's ``get_moshi_lm`` accepts either a single safetensors file or
        a safetensors index; we prefer whichever of
        ``model.safetensors`` / ``model.safetensors.index.json`` exists in
        the checkpoint dir, matching the ``nvidia/personaplex-7b-v1`` layout
        observed on dgxe.
        """
        import glob

        model_path: str = self.vllm_config.model_config.model
        if os.path.isfile(model_path):
            return model_path

        candidates = [
            os.path.join(model_path, "model.safetensors"),
            os.path.join(model_path, "model.safetensors.index.json"),
        ]
        for cand in candidates:
            if os.path.exists(cand):
                return cand

        # Fall back to any ``*.safetensors`` that is NOT a Mimi tokenizer file.
        extras = sorted(
            p for p in glob.glob(os.path.join(model_path, "*.safetensors"))
            if not os.path.basename(p).startswith("tokenizer-")
        )
        if extras:
            return extras[0]

        raise FileNotFoundError(
            f"PersonaPlexUnified: no main LMModel safetensors file found in "
            f"{model_path!r}. Expected ``model.safetensors`` or "
            f"``model.safetensors.index.json`` (see "
            f"design/personaplex/12-dgxe-findings.md)."
        )

    def _ensure_lm_model_loaded(self) -> Any:
        """Construct NVIDIA's real ``LMModel`` + ``LMGen`` on first use.

        Wraps ``_moshi.build_lm_model`` and ``_moshi.build_lm_gen`` (which
        in turn call NVIDIA's ``get_moshi_lm`` / ``LMGen``). The factory
        applies the two PersonaPlex-specific weight patches on LMModel:

        1. Depformer ``self_attn`` in/out projection shape expand
           (``[1, 1, D, 3D]`` → ``[dep_q, 1, D, 3D]``).
        2. Copy keys ``0..7 → 8..15`` for ``depformer_in``, ``depformer_emb``,
           ``linears``, and the depformer gating/attention projections.

        Both patches happen before ``load_state_dict(..., strict=False,
        assign=True)``, so callers do not need to worry about either.

        ``LMGen`` owns the per-frame streaming state (circular cache of
        shape ``[B, num_codebooks, max_delay+3]``) and the sampling logic
        — we reuse it verbatim rather than reimplement the delay
        arithmetic.

        This method is idempotent and is safe to call from ``forward()``.
        It raises ``ImportError`` if the ``moshi`` package is not installed
        (Phase 1 dgxe requirement — see ``_moshi/NOTICE.txt``).
        """
        if self._lm_model is not None and self._lm_gen is not None:
            return self._lm_model

        from ._moshi import build_lm_gen, build_lm_model

        weights_path = self._locate_main_safetensors()
        device = self.vllm_config.device_config.device
        # bf16 matches NVIDIA's reference dgxe deployment; Orin Nano int4
        # quantization happens as a follow-up pass.
        self._lm_model = build_lm_model(
            weights_path,
            device=device,
            dtype=torch.bfloat16,
        )
        self._lm_model.eval()

        # LMGen wraps LMModel and adds streaming state. Sampling defaults
        # mirror NVIDIA's ``offline.py`` reference (use_sampling=True,
        # temp=0.8, top_k=250 for audio; temp_text=0.7, top_k_text=25 for
        # text). Override via ``PersonaPlexConfig._sampling_defaults`` if
        # present so YAML-driven configs can override without touching code.
        hf_cfg = getattr(self.vllm_config.model_config, "hf_config", None)
        sampling = getattr(hf_cfg, "_sampling_defaults", {}) or {}
        mimi_kwargs = getattr(hf_cfg, "mimi_kwargs", None)
        sample_rate = (
            mimi_kwargs.sample_rate if mimi_kwargs is not None
            else self.lm_kwargs_sample_rate_default()
        )
        frame_rate = (
            mimi_kwargs.frame_rate if mimi_kwargs is not None
            else 12.5
        )
        self._lm_gen = build_lm_gen(
            self._lm_model,
            device=device,
            sample_rate=int(sample_rate),
            frame_rate=float(frame_rate),
            use_sampling=True,
            temp=float(sampling.get("audio_temperature", 0.8)),
            temp_text=float(sampling.get("text_temperature", 0.7)),
            top_k=int(sampling.get("audio_top_k", 250)),
            top_k_text=int(sampling.get("text_top_k", 25)),
        )
        logger.info(
            "PersonaPlexUnified: built real LMModel + LMGen from %s "
            "(device=%s, dim=%d, n_q=%d, dep_q=%d, sr=%d, frame_rate=%.2f).",
            weights_path, device,
            self.lm_kwargs.dim, self.lm_kwargs.n_q, self.lm_kwargs.dep_q,
            int(sample_rate), float(frame_rate),
        )
        return self._lm_model

    @staticmethod
    def lm_kwargs_sample_rate_default() -> int:
        """Default Mimi sample rate when no PersonaPlexConfig is attached."""
        return 24_000

    # -- LMGen streaming state management ------------------------------------

    def _reset_for_new_request(self, batch_size: int = 1) -> None:
        """Reset LMGen's streaming state at a request boundary.

        ``LMGen.streaming_forever(B)`` must be called before the first
        ``step()`` to allocate the circular cache. Subsequent requests call
        ``reset_streaming()`` to zero out the offset without re-allocating.
        """
        assert self._lm_gen is not None, (
            "LMGen not built — call _ensure_lm_model_loaded() first."
        )
        if not self._streaming_active:
            self._lm_gen.streaming_forever(batch_size)
            self._streaming_active = True
        else:
            self._lm_gen.reset_streaming()
        self._frame_idx = 0

    # -- Core frame-step helper (standalone-testable) ------------------------

    @torch.no_grad()
    def _step_frame(
        self,
        user_audio_codes: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Run ONE Moshi frame (80 ms) through Helium + Depformer.

        This is the pure computation helper — it only touches the LMGen
        streaming state, so it can be called from a standalone dgxe test
        script WITHOUT any vllm / vllm-omni runtime. ``forward()`` wraps
        this with the vllm-omni runner contract.

        Args:
            user_audio_codes: ``[B, AUDIO_TOKENS_PER_STREAM=8, 1]`` long
                tensor holding the 8 user-audio Mimi codebook entries for
                this frame. If ``None``, we feed NVIDIA's ``SILENCE_TOKENS``
                pattern (TTS-only mode — no user microphone).

        Returns:
            Dict with keys:
              * ``"text_token"``: ``[B]`` long tensor (sampled text token
                for this frame) or ``None`` during the warmup/delay phase.
              * ``"moshi_audio_codes"``: ``[B, AUDIO_TOKENS_PER_STREAM=8]``
                long tensor (sampled Moshi audio codes, rows ``[1..9]`` of
                LMGen's output) or ``None`` during warmup.
              * ``"is_warmup"``: bool — ``True`` if LMGen is still in its
                delay-alignment phase (``offset <= max_delay``).
        """
        assert self._lm_gen is not None, (
            "LMGen not built — call _ensure_lm_model_loaded() first."
        )
        assert self._streaming_active, (
            "LMGen streaming state not initialized — call "
            "_reset_for_new_request() before _step_frame()."
        )

        from ._moshi import get_silence_user_codes

        device = self._lm_model.device
        if user_audio_codes is None:
            user_audio_codes = get_silence_user_codes(device, batch_size=1)
        else:
            user_audio_codes = user_audio_codes.to(device=device, dtype=torch.long)

        # LMGen.step returns ``[B, num_codebooks=17, 1]`` or ``None`` during
        # the first few (max_delay + 1) steps while the delayed codebook
        # pipeline fills up.
        tokens = self._lm_gen.step(input_tokens=user_audio_codes)
        self._frame_idx += 1

        if tokens is None:
            return {
                "text_token": None,
                "moshi_audio_codes": None,
                "is_warmup": True,
            }

        text_token = tokens[:, 0, 0]  # [B]
        moshi_audio = tokens[
            :,
            1 : 1 + self.lm_kwargs.AUDIO_TOKENS_PER_STREAM,
            0,
        ]  # [B, 8]
        return {
            "text_token": text_token,
            "moshi_audio_codes": moshi_audio,
            "is_warmup": False,
        }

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
        """Run one Moshi frame through Helium + Depformer.

        Each ``forward()`` call corresponds to exactly one Moshi frame
        (80 ms at 12.5 Hz). Unlike a text LM, we do NOT iterate the AR loop
        internally — the outer vllm-omni scheduler calls us once per frame
        and we return one sampled text token + 8 Moshi-audio codebook entries.

        **Phase 1 limitations** (tracked as follow-up work):

        1. **Batch size 1 only.** LMGen's streaming state is per-instance;
           true batched inference would require one LMGen per sequence in
           the batch, managed via ``runtime_additional_information``.
        2. **No vLLM paged KV cache.** The LMModel's transformer layers use
           NVIDIA's native ``StreamingContainer`` state, not vLLM's paged
           attention. Acceptable for the single-user robot target; wiring
           paged attention would require modifying LMModel's attention
           modules.
        3. **Reset heuristic.** We reset LMGen state when ``positions`` is
           ``None`` or starts at zero. A more robust approach is a sentinel
           in ``runtime_additional_information[0]["reset_stream"]``; we
           honor both.

        Args:
            input_ids: Unused for PersonaPlex — the model consumes codec
                codes, not text IDs, and those come via
                ``runtime_additional_information[0]["user_audio_codes"]``
                (optional; defaults to SILENCE_TOKENS). vllm-omni still
                passes this through its standard interface.
            positions: Used only to detect request boundaries (first frame
                of a new request starts at position 0).
            runtime_additional_information: List of per-request info dicts
                from the vllm-omni runner. For batch size 1 we use entry
                ``[0]``; higher batch sizes are not yet supported.

        Returns:
            ``OmniOutput`` with:
              * ``text_hidden_states`` = ``None`` (we don't expose Helium's
                intermediate state to the outer sampler; ``prefer_model_sampler``
                is ``True``).
              * ``multimodal_outputs["moshi_audio_codes"]`` = ``[1, 8]``
                long tensor of this frame's Moshi audio codes. Stage 1
                (``PersonaPlexMimiDecoder``) reads this key.
              * ``next_token_id`` = ``[1]`` long tensor holding the sampled
                text token for this frame (or a padding token during warmup).
        """
        self._ensure_lm_model_loaded()

        runtime_ai_list: list[dict[str, Any]] = (
            runtime_additional_information
            or kwargs.get("runtime_additional_information")
            or [{}]
        )
        req_info: dict[str, Any] = runtime_ai_list[0] if runtime_ai_list else {}

        # Reset streaming state at request boundaries.
        should_reset = bool(req_info.get("reset_stream", False))
        if positions is not None and positions.numel() > 0:
            # First position == 0 means first frame of a new request.
            first_pos = int(positions.flatten()[0].item())
            if first_pos == 0:
                should_reset = True
        if not self._streaming_active or should_reset:
            self._reset_for_new_request(batch_size=1)

        # Pull pre-encoded user-audio codes for this frame, if the
        # stage-input processor prepared them. Shape must be
        # ``[1, AUDIO_TOKENS_PER_STREAM=8, 1]``.
        user_codes = req_info.get("user_audio_codes_frame")

        step_result = self._step_frame(user_audio_codes=user_codes)

        device = self._lm_model.device
        if step_result["is_warmup"]:
            # Emit a padding text token (text_padding_token_id from LMModel)
            # and a silence audio column. The stage input processor will
            # drop warmup frames (see stage_input_processors/personaplex.py).
            pad_text = int(self._lm_model.text_padding_token_id)
            next_text = torch.full((1,), pad_text, dtype=torch.long, device=device)
            silence_audio = torch.zeros(
                (1, self.lm_kwargs.AUDIO_TOKENS_PER_STREAM),
                dtype=torch.long,
                device=device,
            )
            return OmniOutput(
                text_hidden_states=None,
                multimodal_outputs={
                    "moshi_audio_codes": silence_audio,
                    "is_warmup_frame": True,
                },
                next_token_id=next_text,
            )

        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={
                "moshi_audio_codes": step_result["moshi_audio_codes"],
                "is_warmup_frame": False,
            },
            next_token_id=step_result["text_token"],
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
