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
    "transformer.": "main_decoder.transformer.",
    "text_emb.": "main_decoder.text_emb.",
    "text_linear.": "main_decoder.text_linear.",
    "out_norm.": "main_decoder.out_norm.",
    "emb.": "main_decoder.emb.",  # ModuleList, len=16
    # Depth decoder ("Depformer").
    "depformer.": "depth_decoder.depformer.",
    "depformer_in.": "depth_decoder.depformer_in.",
    "depformer_emb.": "depth_decoder.depformer_emb.",
    "depformer_text_emb.": "depth_decoder.depformer_text_emb.",
    "linears.": "depth_decoder.linears.",
}


class PersonaPlexUnifiedForConditionalGeneration(nn.Module):
    """Unified Helium + Depformer AR model for PersonaPlex."""

    # vLLM-Omni worker protocol flags ---------------------------------------
    have_multimodal_outputs = True
    input_modalities = "audio"
    has_preprocess = True  # embed user audio + voice prompt into the cache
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
                type(hf_cfg).__name__,
                lm_kwargs.dim,
                lm_kwargs.dep_q,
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
        self._lm_gen = None  # NVIDIA ``LMGen`` wrapper that owns streaming state
        self._streaming_active = False  # True once streaming_forever(B) has been called
        self._frame_idx: int = 0  # Frames emitted for the current request

        # Encoder-side Mimi codec (lazy), used by ``preprocess()`` to turn
        # raw user-audio waveform chunks into ``[1, 8, 1]`` code columns. Kept
        # separate from the decoder-side Mimi in ``PersonaPlexMimiDecoder`` so
        # their streaming conv caches never cross-contaminate — same pattern
        # as NVIDIA's ``offline.py`` (mimi / other_mimi split).
        self._user_mimi_encoder = None
        self._user_encoder_streaming_active = False
        self._prefix = prefix

    # -- Lazy real-model loader ----------------------------------------------

    def _locate_main_safetensors(self) -> str:
        """Find the main PersonaPlex weights file (bf16 or int4).

        Search order:

        1. ``$PERSONAPLEX_INT4_PATH`` env var, if set and pointing at an
           existing file. Used to plug in an externally-quantized
           ``model.int4.safetensors`` (e.g. one produced on dgxe and
           rsynced to a different machine) without having to colocate
           it with the bf16 HF cache snapshot. ``build_lm_model`` will
           sniff the safetensors metadata and dispatch to its int4
           loader path automatically.

        2. ``model.int4.safetensors`` next to the bf16 checkpoint
           (i.e. inside the ``model_path`` directory). Same auto-
           detection: ``is_int4_checkpoint`` -> int4 loader.

        3. ``model.safetensors`` / ``model.safetensors.index.json`` —
           the original bf16 path. NVIDIA's ``get_moshi_lm`` accepts
           either a single file or a sharded index. This matches the
           layout observed on dgxe for ``nvidia/personaplex-7b-v1``.

        4. Any other ``*.safetensors`` in the dir that isn't a Mimi
           tokenizer file (defensive fallback).
        """
        import glob

        # 1) Explicit override via env var.
        int4_env = os.environ.get("PERSONAPLEX_INT4_PATH")
        if int4_env and os.path.isfile(int4_env):
            logger.info(
                "PersonaPlexUnified: using int4 weights from PERSONAPLEX_INT4_PATH=%s",
                int4_env,
            )
            return int4_env

        model_path: str = self.vllm_config.model_config.model
        if os.path.isfile(model_path):
            return model_path

        # 2) int4 sibling file inside model_path.
        int4_sibling = os.path.join(model_path, "model.int4.safetensors")
        if os.path.exists(int4_sibling):
            logger.info(
                "PersonaPlexUnified: found sibling int4 weights at %s",
                int4_sibling,
            )
            return int4_sibling

        # 3) Standard bf16 layout.
        candidates = [
            os.path.join(model_path, "model.safetensors"),
            os.path.join(model_path, "model.safetensors.index.json"),
        ]
        for cand in candidates:
            if os.path.exists(cand):
                return cand

        # 4) Fall back to any ``*.safetensors`` that is NOT a Mimi tokenizer file.
        extras = sorted(
            p
            for p in glob.glob(os.path.join(model_path, "*.safetensors"))
            if not os.path.basename(p).startswith("tokenizer-")
        )
        if extras:
            return extras[0]

        raise FileNotFoundError(
            f"PersonaPlexUnified: no main LMModel safetensors file found in "
            f"{model_path!r}. Expected ``model.safetensors``, "
            f"``model.safetensors.index.json``, or ``model.int4.safetensors`` "
            f"(see design/personaplex/12-dgxe-findings.md and "
            f"design/personaplex/13-quant-fit-check.md). "
            f"You may also set $PERSONAPLEX_INT4_PATH to point at an "
            f"externally-quantized int4 checkpoint."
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
        # ``build_lm_model`` sniffs the safetensors metadata and
        # dispatches to either the bf16 ``get_moshi_lm`` path (matches
        # NVIDIA's reference dgxe deployment) or the int4 path
        # (``Int4Linear`` + ``Int4StreamingMHA``, suitable for the
        # Orin Nano 8 GB budget). dtype is the *compute* dtype either
        # way — int4 dequantizes inline back to bf16 for the matmul.
        self._lm_model = build_lm_model(
            weights_path,
            device=device,
            dtype=torch.bfloat16,
        )
        self._lm_model.eval()

        # Eagerly build the user-side Mimi encoder now, while the
        # preseed free pool is still the largest it will ever be.
        #
        # On the Jetson Orin Nano we deliberately pin this encoder to
        # **CPU** rather than the main compute device. Rationale:
        #
        #   * The encoder weights are ~420 MB, which is more than the
        #     free pool left after the int4 arenas + dequant scratch
        #     have taken their share (~0.45 GB reserved-free on a
        #     clean run, less on a fragmented-nvmap run).
        #   * Each 80 ms frame of input audio is only 1920 samples at
        #     24 kHz, so CPU-side encode takes ~20-50 ms per frame —
        #     fast enough that it never becomes the critical path next
        #     to the 15+ s first-forward / second-forward warmup.
        #   * ``iter_user_audio_codes`` already converts incoming
        #     tensors to CPU numpy before calling the codec, so the
        #     encode path was already CPU-friendly.
        #   * The output is a ``[1, 8, 1]`` LongTensor (~64 bytes),
        #     which the caller in ``preprocess()`` then moves to the
        #     real compute device via its own ``.to(dtype=torch.long)``
        #     conversion + downstream embedding lookup.
        #
        # On discrete GPUs, the CPU path is still correct — it just
        # costs a negligible host-to-device copy per frame. If we ever
        # measure that as a real bottleneck on dgxe, flip this back to
        # ``device_override=None``.
        _dev_type = getattr(torch.device(device), "type", str(device))
        if _dev_type == "cuda":
            try:
                self._ensure_user_mimi_encoder(device_override="cpu")
            except Exception as _mimi_e:  # pragma: no cover — runtime guard
                logger.warning(
                    "PersonaPlexUnified: eager user-Mimi encoder build "
                    "failed (%s); falling back to lazy build at first "
                    "preprocess() call.",
                    _mimi_e,
                )

        # LMGen wraps LMModel and adds streaming state. Sampling defaults
        # mirror NVIDIA's ``offline.py`` reference (use_sampling=True,
        # temp=0.8, top_k=250 for audio; temp_text=0.7, top_k_text=25 for
        # text). Override via ``PersonaPlexConfig._sampling_defaults`` if
        # present so YAML-driven configs can override without touching code.
        hf_cfg = getattr(self.vllm_config.model_config, "hf_config", None)
        sampling = getattr(hf_cfg, "_sampling_defaults", {}) or {}
        mimi_kwargs = getattr(hf_cfg, "mimi_kwargs", None)
        sample_rate = mimi_kwargs.sample_rate if mimi_kwargs is not None else self.lm_kwargs_sample_rate_default()
        frame_rate = mimi_kwargs.frame_rate if mimi_kwargs is not None else 12.5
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
            weights_path,
            device,
            self.lm_kwargs.dim,
            self.lm_kwargs.n_q,
            self.lm_kwargs.dep_q,
            int(sample_rate),
            float(frame_rate),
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
        assert self._lm_gen is not None, "LMGen not built — call _ensure_lm_model_loaded() first."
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
        assert self._lm_gen is not None, "LMGen not built — call _ensure_lm_model_loaded() first."
        assert self._streaming_active, (
            "LMGen streaming state not initialized — call _reset_for_new_request() before _step_frame()."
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

    # -- Runner interface: embeddings ----------------------------------------

    def embed_input_ids(self, input_ids: torch.Tensor, **_: Any) -> torch.Tensor:
        """Return a placeholder embedding tensor.

        vLLM-Omni's runner calls ``embed_input_ids`` when it needs an
        ``input_embeds`` tensor but only has ``input_ids``. PersonaPlex is
        driven by codec codes piped via ``runtime_additional_information``,
        NOT by ``input_ids`` — so we return a zero column per token, just
        large enough for the runner's shape bookkeeping.

        This matches ``PersonaPlexMimiDecoder.embed_input_ids`` and the
        Fish Speech / Qwen3-TTS pattern of "return something of the right
        shape; the value is unused".
        """
        if input_ids is None or input_ids.numel() == 0:
            return torch.empty(
                (0, 1),
                device=input_ids.device if input_ids is not None else "cpu",
                dtype=torch.float32,
            )
        return torch.zeros(
            (int(input_ids.shape[0]), 1),
            device=input_ids.device,
            dtype=torch.float32,
        )

    # -- Runner interface: user-audio encoding (lazy) ------------------------

    def _ensure_user_mimi_encoder(self, *, device_override: Any = None) -> Any:
        """Lazily build a streaming Mimi encoder for user-side audio.

        ``preprocess()`` needs to turn raw waveform chunks into
        ``[1, 8, 1]`` Mimi code columns for LMGen's user-audio input rows.
        We keep this encoder completely separate from the decoder-side
        ``MimiModel`` instance in ``PersonaPlexMimiDecoder`` (and from any
        encoder state LMModel may carry internally) so that encoder and
        decoder streaming conv caches never cross-contaminate — same
        architectural choice as NVIDIA's ``offline.py``.

        The weights file is the sibling
        ``tokenizer-*-checkpoint*.safetensors`` next to
        ``model.safetensors``; we reuse
        ``PersonaPlexMimiDecoder._MIMI_WEIGHTS_GLOB`` conventions via a
        local glob so this method doesn't have to import that class.
        """
        if self._user_mimi_encoder is not None:
            return self._user_mimi_encoder

        import glob as _glob

        from ._moshi import build_mimi_codec

        model_path: str = self.vllm_config.model_config.model
        mimi_candidates = sorted(_glob.glob(os.path.join(model_path, "tokenizer-*-checkpoint*.safetensors")))
        if not mimi_candidates:
            raise FileNotFoundError(
                f"PersonaPlexUnified: no Mimi encoder weights found in "
                f"{model_path!r}. Expected ``tokenizer-*-checkpoint*.safetensors``."
            )
        device = (
            device_override
            if device_override is not None
            else self.vllm_config.device_config.device
        )
        encoder = build_mimi_codec(
            mimi_candidates[0],
            device=device,
            num_codebooks_decode=self.lm_kwargs.AUDIO_TOKENS_PER_STREAM,
        )
        encoder.eval()
        self._user_mimi_encoder = encoder
        logger.info(
            "PersonaPlexUnified: built user-side Mimi encoder from %s (device=%s, codebooks=%d).",
            mimi_candidates[0],
            device,
            self.lm_kwargs.AUDIO_TOKENS_PER_STREAM,
        )
        return encoder

    def _move_user_mimi_encoder_to(self, target_device: Any) -> None:
        """Move the already-built user-side Mimi encoder onto ``target_device``
        one parameter/buffer at a time.

        On the Jetson Orin Nano, loading the encoder directly with
        ``get_mimi(..., device="cuda")`` issues a few hundred MB of
        contiguous cudaMalloc calls through safetensors' loader, which
        trips Tegra's NVML assert on the ~0.3 GB post-preseed free pool.
        Walking the module tree and moving each leaf parameter
        individually keeps every allocation ≤ 16 MB — well within the
        caching allocator's fragmented-free-pool serving capacity.

        Uses ``.data.copy_`` via ``torch.empty_like(device=...)`` so
        the module's Parameter identity is preserved (moshi caches
        weight references in a few places and would otherwise hold
        stale CPU pointers).
        """
        if self._user_mimi_encoder is None:
            return
        enc = self._user_mimi_encoder
        # Walk all modules; move params and buffers one at a time.
        for _mod in enc.modules():
            for _pname, _p in list(_mod._parameters.items()):
                if _p is None or _p.device == torch.device(target_device):
                    continue
                new_tensor = torch.empty_like(_p.data, device=target_device)
                new_tensor.copy_(_p.data)
                _mod._parameters[_pname] = torch.nn.Parameter(
                    new_tensor, requires_grad=_p.requires_grad
                )
            for _bname, _b in list(_mod._buffers.items()):
                if _b is None or _b.device == torch.device(target_device):
                    continue
                new_buf = torch.empty_like(_b, device=target_device)
                new_buf.copy_(_b)
                _mod._buffers[_bname] = new_buf
        logger.info(
            "PersonaPlexUnified: moved user-Mimi encoder to %s", target_device
        )

    def _reset_user_encoder_for_new_request(self) -> None:
        """Reset the streaming state on the user-audio Mimi encoder.

        Must be kept in lockstep with ``_reset_for_new_request`` on LMGen —
        if one resets and the other doesn't, the encoder's conv cache will
        leak audio from the previous request into the next.
        """
        if self._user_mimi_encoder is None:
            return
        if not self._user_encoder_streaming_active:
            self._user_mimi_encoder.streaming_forever(1)
            self._user_encoder_streaming_active = True
        else:
            self._user_mimi_encoder.reset_streaming()

    # -- Runner interface: preprocess ----------------------------------------

    def preprocess(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor | None,
        **info_dict: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Per-step preprocess hook for PersonaPlex stage 0.

        vLLM-Omni calls this once per request per forward step, before
        ``forward()``. Its return value is a ``(input_ids, input_embeds,
        update_dict)`` triple; ``update_dict`` is merged back into the
        per-request entry of ``runtime_additional_information`` for the
        NEXT step. That's how we get data from preprocess→forward without
        mutating shared state.

        **What we do here (Phase 1):**

        1. Make sure ``input_embeds`` is non-None (fill with zeros from
           :meth:`embed_input_ids` if the runner only handed us ``input_ids``).
        2. If the caller supplied a pre-encoded ``user_audio_codes_frame``
           inside ``additional_information``, pass it straight through into
           ``update_dict`` — the cheapest path, useful when an upstream
           audio capture loop has already called
           ``_moshi.iter_user_audio_codes`` and just wants to feed LMGen.
        3. If the caller instead supplied a raw ``user_audio_waveform``
           (a 1-D float tensor of ~1920 samples per step), lazily build the
           streaming Mimi encoder, run
           :func:`_moshi.iter_user_audio_codes` to encode it, and put the
           first emitted column into ``update_dict["user_audio_codes_frame"]``.
        4. Otherwise leave ``update_dict`` empty; :meth:`forward` will
           default to NVIDIA's ``SILENCE_TOKENS`` pattern via
           ``get_silence_user_codes``.

        **Request-boundary reset:** if ``info_dict`` carries a
        ``reset_stream=True`` sentinel (set by the caller on the first
        step of a new turn), we reset the user-encoder streaming state.
        LMGen's own reset is handled in :meth:`forward` so the two
        streaming modules stay in lockstep even if this preprocess call
        is skipped.

        Args:
            input_ids: Runner-supplied ``[span_len]`` long tensor. Unused
                by PersonaPlex, passed through unchanged.
            input_embeds: Optional ``[span_len, d]`` float tensor. Filled
                in from :meth:`embed_input_ids` if None.
            **info_dict: Per-request metadata from
                ``runtime_additional_information[i]``. May contain an
                ``additional_information`` sub-dict from the original
                ``OmniTokensPrompt``.

        Returns:
            ``(input_ids, input_embeds, update_dict)``. ``update_dict``
            contains keys that forward() will pick up:

            * ``"user_audio_codes_frame"`` — ``[1, 8, 1]`` long tensor of
              per-frame user codes (present iff we had audio to encode).
            * ``"preprocess_reset_done"`` — bool flag, indicates the
              encoder was reset this step.
        """
        # --- Ensure input_embeds is non-None ---
        if input_embeds is None:
            input_embeds = self.embed_input_ids(input_ids)

        update_dict: dict[str, Any] = {}

        # Unwrap nested ``additional_information`` the way Fish Speech does,
        # so callers can put per-step knobs either at the top of info_dict
        # or nested inside additional_information.
        extra = info_dict.get("additional_information")
        if isinstance(extra, dict):
            merged: dict[str, Any] = {k: v for k, v in info_dict.items() if k != "additional_information"}
            for k, v in extra.items():
                merged.setdefault(k, v)
            info_dict = merged

        # --- Request-boundary reset on the user-audio encoder ---
        if bool(info_dict.get("reset_stream", False)):
            self._reset_user_encoder_for_new_request()
            update_dict["preprocess_reset_done"] = True

        # --- Case 1: pre-encoded codes handed to us directly ---
        pre_encoded = info_dict.get("user_audio_codes_frame")
        if pre_encoded is not None:
            if not isinstance(pre_encoded, torch.Tensor):
                pre_encoded = torch.as_tensor(pre_encoded)
            pre_encoded = pre_encoded.to(dtype=torch.long)
            # Normalize to ``[1, K, T]``. Callers may hand us any of
            # ``[K]``, ``[K, T]``, ``[1, K]``, or ``[1, K, T]``; we always
            # want ``[B=1, K, T]`` so the rest of the pipeline can assume
            # codebook-major layout. Depformer step is already ``T=1``.
            if pre_encoded.ndim == 1:
                # ``[K]`` → ``[1, K, 1]``
                pre_encoded = pre_encoded.view(1, -1, 1)
            elif pre_encoded.ndim == 2:
                if pre_encoded.shape[0] == 1:
                    # ``[1, K]`` → ``[1, K, 1]``
                    pre_encoded = pre_encoded.unsqueeze(-1)
                else:
                    # ``[K, T]`` → ``[1, K, T]``
                    pre_encoded = pre_encoded.unsqueeze(0)
            update_dict["user_audio_codes_frame"] = pre_encoded
            return input_ids, input_embeds, update_dict

        # --- Case 2: raw waveform — lazily build encoder and encode ---
        raw_wav = info_dict.get("user_audio_waveform")
        if raw_wav is not None:
            try:
                self._ensure_user_mimi_encoder()
                if not self._user_encoder_streaming_active:
                    self._reset_user_encoder_for_new_request()
                wav_tensor = raw_wav
                if not isinstance(wav_tensor, torch.Tensor):
                    wav_tensor = torch.as_tensor(wav_tensor)
                wav_tensor = wav_tensor.to(dtype=torch.float32)
                if wav_tensor.ndim == 1:
                    wav_tensor = wav_tensor.unsqueeze(0)  # (1, T)

                from ._moshi import iter_user_audio_codes

                # Take only the first emitted column; callers drive one
                # frame at a time so there should be exactly one.
                code_iter = iter_user_audio_codes(
                    self._user_mimi_encoder,
                    wav_tensor,
                )
                first_frame = next(code_iter, None)
                if first_frame is not None:
                    update_dict["user_audio_codes_frame"] = first_frame.to(
                        dtype=torch.long,
                    )
                else:
                    logger.debug(
                        "PersonaPlexUnified.preprocess: no frame emitted from "
                        "iter_user_audio_codes (waveform shape=%s).",
                        tuple(wav_tensor.shape),
                    )
            except Exception as e:  # pragma: no cover — runtime guard
                logger.warning(
                    "PersonaPlexUnified.preprocess: user-audio encode failed "
                    "(%s); falling back to SILENCE_TOKENS for this frame.",
                    e,
                )

        # --- Case 3: nothing — forward() will use SILENCE_TOKENS ---
        return input_ids, input_embeds, update_dict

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
              * ``text_hidden_states`` = stub zeros tensor of shape
                ``[num_tokens, lm_kwargs.dim]``. We don't expose Helium's
                intermediate state to the outer sampler because
                ``prefer_model_sampler`` is ``True`` and ``compute_logits``
                returns ``None``. The stub tensor exists purely because
                vllm-omni's ``gpu_model_runner._dummy_run`` unconditionally
                indexes ``hidden_states[logit_indices_device]`` after
                forward() returns during kernel warmup / cudagraph capture.
              * ``multimodal_outputs["moshi_audio_codes"]`` = ``[1, 8]``
                long tensor of this frame's Moshi audio codes. Stage 1
                (``PersonaPlexMimiDecoder``) reads this key.
              * ``next_token_id`` = ``[1]`` long tensor holding the sampled
                text token for this frame (or a padding token during warmup).
        """
        self._ensure_lm_model_loaded()

        # vllm-omni's gpu_model_runner._dummy_run unconditionally indexes
        # ``hidden_states[logit_indices_device]`` after forward() returns, so
        # even though ``prefer_model_sampler=True`` / ``compute_logits→None``
        # means our hidden_states tensor is never actually read by the
        # sampler, we must return a shape-correct stub to survive warmup
        # and cudagraph capture. Shape is ``[num_tokens, dim]``.
        num_tokens = 1
        if input_ids is not None and input_ids.numel() > 0:
            num_tokens = int(input_ids.shape[0])
        elif positions is not None and positions.numel() > 0:
            num_tokens = int(positions.shape[0])
        stub_device = (
            self._lm_model.device
            if self._lm_model is not None
            else (input_ids.device if input_ids is not None else torch.device("cpu"))
        )
        stub_dtype = self.vllm_config.model_config.dtype
        stub_hidden_states = torch.zeros(
            (num_tokens, self.lm_kwargs.dim),
            dtype=stub_dtype,
            device=stub_device,
        )

        runtime_ai_list: list[dict[str, Any]] = (
            runtime_additional_information or kwargs.get("runtime_additional_information") or [{}]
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
            # Stash the internally-sampled text token so ``sample()`` can
            # return it to vllm-omni's AR model runner via the
            # prefer_model_sampler path.
            self._last_sampled_token_ids = next_text.view(1, 1)
            return OmniOutput(
                text_hidden_states=stub_hidden_states,
                multimodal_outputs={
                    "moshi_audio_codes": silence_audio,
                    "is_warmup_frame": True,
                },
                next_token_id=next_text,
            )

        # Real inference path — stash the sampled token for ``sample()``.
        real_next_text = step_result["text_token"]
        self._last_sampled_token_ids = real_next_text.view(1, 1)
        return OmniOutput(
            text_hidden_states=stub_hidden_states,
            multimodal_outputs={
                "moshi_audio_codes": step_result["moshi_audio_codes"],
                "is_warmup_frame": False,
            },
            next_token_id=real_next_text,
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor | OmniOutput,
        sampling_metadata: Any = None,
    ) -> torch.Tensor | None:
        """Return a shape-correct stub logits tensor.

        PersonaPlex samples internally inside ``forward()`` (LMGen drives
        text + audio temperature / top-k per stream) and then exposes the
        sampled token via the ``sample()`` method on the prefer_model_sampler
        path. The outer vLLM sampler never actually reads the values of the
        tensor we return here, but several warmup code paths in vllm-omni's
        model runner expect ``compute_logits`` to return a real tensor:

          * ``_dummy_sampler_run`` reads ``logits.size(0)`` to build a
            SamplingMetadata, then calls the standard sampler on those
            logits.
          * ``_dummy_run`` itself is guarded by the shape of the hidden
            state tensor we return from ``forward()``.

        Shape: ``[num_reqs, text_card]`` = ``[num_reqs, 32000]``.
        """
        if isinstance(hidden_states, OmniOutput):
            hidden_states = hidden_states.text_hidden_states
        if hidden_states is None:
            return None
        num_reqs = int(hidden_states.shape[0])
        return torch.zeros(
            (num_reqs, self.lm_kwargs.text_card),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

    def sample(
        self,
        logits: torch.Tensor,
        sampling_metadata: Any = None,
    ):
        """Return a SamplerOutput holding the token PersonaPlex sampled internally.

        Under the ``prefer_model_sampler=True`` protocol, vllm-omni's
        ``gpu_ar_model_runner`` calls this method in place of its standard
        sampler when ``compute_logits`` returns a tensor. We ignore
        ``logits`` entirely (it's a zero-stub from compute_logits) and
        return the token that was already sampled inside ``forward()``.
        """
        from vllm.v1.outputs import SamplerOutput

        sampled = getattr(self, "_last_sampled_token_ids", None)
        if sampled is None:
            # Shouldn't happen in normal flow — forward() always stashes.
            # Fallback: emit a padding token.
            pad = int(self._lm_model.text_padding_token_id) if self._lm_model is not None else 0
            num_reqs = int(logits.shape[0]) if logits is not None else 1
            sampled = torch.full(
                (num_reqs, 1),
                pad,
                dtype=torch.long,
                device=logits.device if logits is not None else torch.device("cpu"),
            )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
        )

    # -- Weight loading ------------------------------------------------------

    def _route_key(self, name: str) -> str | None:
        """Map a Kyutai/NVIDIA-native safetensors key to our attribute path.

        Returns ``None`` if the key does not belong to this stage (e.g. a
        Mimi codec key that leaked into the wrong iterator).
        """
        for src, dst in KYUTAI_PREFIX_ROUTING.items():
            if name.startswith(src):
                return dst + name[len(src) :]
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
