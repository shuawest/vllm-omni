"""PersonaPlex -- Mimi codec decoder (Stage 1).

Consumes flat codec tokens emitted by the unified AR stage (stage 0) and
decodes them to a 24 kHz waveform via the vendored NVIDIA Mimi codec.

Structurally analogous to ``FishSpeechDACDecoder`` and ``Qwen3TTSCode2Wav``
but with PersonaPlex-specific wrinkles:

1. **Mimi weights live in a separate file.** The main ``model.safetensors``
   holds only the ``LMModel`` (Helium + depth decoder). Mimi weights live in
   a sibling file named ``tokenizer-<hash>-checkpoint<N>.safetensors``, which
   we locate by glob within the model snapshot directory.
2. **8 decode codebooks, not 16.** NVIDIA's reference loader calls
   ``model.set_num_codebooks(8)`` after construction so only the Moshi-audio
   half of the dual-stream buffer is decoded at inference time. The user-audio
   half (rows ``[8..15]``) is dropped by the stage input processor before the
   codes reach this stage.
3. **Lazy codec load.** We defer codec construction until the first
   ``forward()`` call — this mirrors the DAC decoder pattern and keeps
   CPU-side startup fast.

Status: skeleton. ``_ensure_codec_loaded`` currently raises because the
vendored Mimi module has not yet been dropped into ``_moshi/``; the unit
test path will exercise this once the vendoring lands.
"""

from __future__ import annotations

import glob
import os
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger

from vllm_omni.model_executor.models.output_templates import OmniOutput

from .configuration_personaplex import PersonaPlexConfig, PersonaPlexMimiKwargs

logger = init_logger(__name__)


_MIMI_WEIGHTS_GLOB = "tokenizer-*-checkpoint*.safetensors"


class PersonaPlexMimiDecoder(nn.Module):
    """Stage-1 Mimi decoder for PersonaPlex.

    Runs inside a vLLM-Omni ``GPUGenerationModelRunner`` (``worker_type:
    generation``), not an AR worker — it is a single-shot codec decode per
    request.

    Input layout (from ``stage_input_processors/personaplex.py::unified2mimi``):

        input_ids : 1-D int64 tensor of length ``Q * T`` where
                    ``Q == num_codebooks_decode == 8`` and ``T`` is the
                    number of Moshi frames produced by stage 0. The tensor is
                    **codebook-major**: ``[cb0_f0, cb0_f1, ..., cb0_fT,
                    cb1_f0, ...]``. This matches Fish Speech / Qwen3-TTS
                    conventions so that ``codec_chunk_frames`` style
                    streaming can be enabled later with no layout change.
    """

    # vLLM-Omni worker protocol hooks ----------------------------------------
    input_modalities = "audio"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.vllm_config = vllm_config
        self.model_path: str = vllm_config.model_config.model

        # Pull Mimi hyperparameters from the typed PersonaPlexConfig if it was
        # installed as ``hf_config``; fall back to defaults otherwise so that
        # a tiny-config CI test can instantiate us without a full config.json.
        hf_cfg = getattr(vllm_config.model_config, "hf_config", None)
        if isinstance(hf_cfg, PersonaPlexConfig):
            self._mimi_kwargs: PersonaPlexMimiKwargs = hf_cfg.mimi_kwargs
        else:
            self._mimi_kwargs = PersonaPlexMimiKwargs()

        # vLLM-Omni runner protocol flags (cargo-culted from FishSpeechDACDecoder
        # and Qwen3TTSCode2Wav; see those for inline docs).
        self.have_multimodal_outputs = True
        self.has_preprocess = False
        self.has_postprocess = False
        self.enable_update_additional_information = True
        self.requires_raw_input_tokens = True

        self._codec: nn.Module | None = None
        self._num_codebooks: int = self._mimi_kwargs.num_codebooks_decode
        self._output_sample_rate: int = self._mimi_kwargs.sample_rate

    # -- Codec loading -------------------------------------------------------

    def _locate_mimi_safetensors(self) -> str:
        """Find the Mimi weights file inside the model snapshot directory.

        PersonaPlex ships Mimi as ``tokenizer-<hash>-checkpoint<N>.safetensors``
        alongside ``model.safetensors``. We accept any file matching the glob
        and error out on zero or multiple matches.
        """
        candidates = sorted(glob.glob(os.path.join(self.model_path, _MIMI_WEIGHTS_GLOB)))
        if not candidates:
            raise FileNotFoundError(
                f"No Mimi codec weights found in {self.model_path!r}. "
                f"Expected a file matching glob {_MIMI_WEIGHTS_GLOB!r} (e.g. "
                f"tokenizer-e351c8d8-checkpoint125.safetensors)."
            )
        if len(candidates) > 1:
            logger.warning(
                "Multiple Mimi codec candidates found in %s: %s. Using %s.",
                self.model_path,
                candidates,
                candidates[0],
            )
        return candidates[0]

    def _ensure_codec_loaded(self) -> None:
        if self._codec is not None:
            return
        codec_path = self._locate_mimi_safetensors()

        # NOTE(vllm-omni): MimiModel lives in the vendored _moshi subpackage.
        # That subpackage is a placeholder until the NVIDIA sources are
        # dropped in (see _moshi/NOTICE.txt). Import lazily and raise a
        # clear error until it exists.
        try:
            from ._moshi.compression import MimiModel  # type: ignore
        except ImportError as e:
            raise NotImplementedError(
                "PersonaPlex Mimi decoder requires the vendored _moshi "
                "subpackage to be populated. This is tracked as step 5a of "
                "design/personaplex/11-work-breakdown.md; until then this "
                "stage cannot run."
            ) from e

        import safetensors.torch

        state_dict = safetensors.torch.load_file(codec_path)
        codec = MimiModel.from_state_dict(  # type: ignore[attr-defined]
            state_dict,
            num_codebooks_decode=self._num_codebooks,
        )

        device = self.vllm_config.device_config.device
        codec = codec.to(device=device, dtype=torch.float32)
        codec.eval()
        self._codec = codec
        logger.info(
            "PersonaPlex Mimi codec loaded from %s (device=%s, sr=%d, decode_cb=%d)",
            codec_path,
            device,
            self._output_sample_rate,
            self._num_codebooks,
        )

    # -- Runner interface ----------------------------------------------------

    def embed_input_ids(self, input_ids: torch.Tensor, **_: Any) -> torch.Tensor:
        # GenerationModelRunner expects ``embed_input_ids`` to return *some*
        # tensor of shape ``[T, d]``. The value is unused because we don't
        # have an LLM here, but the shape has to be consistent. Mirroring
        # FishSpeechDACDecoder: return a zero column per token.
        if input_ids.numel() == 0:
            return torch.empty((0, 1), device=input_ids.device, dtype=torch.float32)
        return torch.zeros((input_ids.shape[0], 1), device=input_ids.device, dtype=torch.float32)

    def compute_logits(self, hidden_states, sampling_metadata=None):
        return None

    def _split_request_ids(
        self,
        ids: torch.Tensor,
        seq_token_counts: list[int] | None = None,
    ) -> list[torch.Tensor]:
        """Split a flat ``input_ids`` tensor into per-request sub-tensors.

        Mirrors FishSpeechDACDecoder's implementation; see comments there.
        """
        if seq_token_counts is not None and len(seq_token_counts) > 1:
            boundaries = [0]
            for count in seq_token_counts:
                boundaries.append(boundaries[-1] + count)
            n = ids.numel()
            return [ids[boundaries[i] : min(boundaries[i + 1], n)] for i in range(len(seq_token_counts))]
        if is_forward_context_available():
            slices = getattr(get_forward_context(), "ubatch_slices", None)
            if slices is not None and len(slices) > 1 and not any(hasattr(s, "token_slice") for s in slices):
                boundaries = [0]
                for s in slices:
                    boundaries.append(boundaries[-1] + s)
                return [ids[boundaries[i] : boundaries[i + 1]] for i in range(len(boundaries) - 1)]
        return [ids]

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        runtime_additional_information: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> OmniOutput:
        self._ensure_codec_loaded()
        assert self._codec is not None

        q = self._num_codebooks
        sr_val = self._output_sample_rate
        sr_tensor = torch.tensor(sr_val, dtype=torch.int32)
        empty = torch.zeros((0,), dtype=torch.float32)

        if input_ids is None or input_ids.numel() == 0:
            return OmniOutput(
                text_hidden_states=None,
                multimodal_outputs={"model_outputs": [empty], "sr": [sr_tensor]},
            )

        ids = input_ids.reshape(-1).to(dtype=torch.long)
        request_ids_list = self._split_request_ids(ids, kwargs.get("seq_token_counts"))

        batch_codes: list[torch.Tensor] = []
        valid_indices: list[int] = []
        for i, req_ids in enumerate(request_ids_list):
            n = int(req_ids.numel())
            if n == 0 or n % q != 0:
                if n > 0:
                    logger.warning(
                        "PersonaPlex Mimi decoder: input_ids length %d not divisible "
                        "by num_codebooks %d; returning empty audio for request %d.",
                        n, q, i,
                    )
                continue
            frames = n // q
            codes_qf = req_ids.reshape(q, frames)  # [Q, T]
            batch_codes.append(codes_qf)
            valid_indices.append(i)

        if not batch_codes:
            return OmniOutput(
                text_hidden_states=None,
                multimodal_outputs={
                    "model_outputs": [empty] * len(request_ids_list),
                    "sr": [sr_tensor] * len(request_ids_list),
                },
            )

        # Pad to the longest sequence in the batch. MimiModel.decode expects
        # a dense ``[B, Q, T]`` tensor; we trim per-request again below.
        feature_lengths = torch.tensor(
            [c.shape[1] for c in batch_codes],
            device=batch_codes[0].device,
            dtype=torch.long,
        )
        max_frames = int(feature_lengths.max().item())
        batch_size = len(batch_codes)
        codes_bqf = torch.zeros(
            (batch_size, q, max_frames),
            device=batch_codes[0].device,
            dtype=torch.long,
        )
        for i, codes_qf in enumerate(batch_codes):
            codes_bqf[i, :, : int(feature_lengths[i].item())] = codes_qf

        # NVIDIA's MimiModel.decode returns a ``[B, 1, samples]`` float tensor
        # on the same device as the input. (We will confirm + adjust when the
        # vendored sources land.)
        wav_batch = self._codec.decode(codes_bqf)  # type: ignore[attr-defined]
        if isinstance(wav_batch, tuple):
            wav_batch = wav_batch[0]

        num_req = len(request_ids_list)
        audios: list[torch.Tensor] = [empty] * num_req
        srs = [sr_tensor] * num_req
        for j, idx in enumerate(valid_indices):
            # Trim to the actual number of samples for this request (Mimi's
            # frame→sample ratio is exactly ``sample_rate / frame_rate``).
            total_frames = int(feature_lengths[j].item())
            samples = int(round(total_frames * (sr_val / self._mimi_kwargs.frame_rate)))
            wav = wav_batch[j, 0, : max(samples, wav_batch.shape[-1])]
            audios[idx] = wav.detach().to(dtype=torch.float32, device="cpu").reshape(-1)

        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={"model_outputs": audios, "sr": srs},
        )

    def make_omni_output(self, model_outputs, **kwargs: Any) -> OmniOutput:
        if isinstance(model_outputs, OmniOutput):
            return model_outputs
        if not (isinstance(model_outputs, tuple) and len(model_outputs) == 2):
            raise TypeError(
                f"PersonaPlexMimiDecoder expected (audio_tensor, sr), got {type(model_outputs)}"
            )
        audio_tensor, sr = model_outputs
        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={"model_outputs": audio_tensor, "sr": sr},
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Mimi weights come from the sibling ``tokenizer-*.safetensors`` file,
        # not from the main ``model.safetensors`` iterator that vLLM-Omni hands
        # us here. We intentionally consume ``weights`` to avoid back-pressure
        # on the caller and return an empty loaded set.
        for _name, _tensor in weights:
            pass
        return set()
