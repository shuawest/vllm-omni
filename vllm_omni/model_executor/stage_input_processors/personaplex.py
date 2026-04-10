"""Stage input processors for PersonaPlex.

Pipes:
    Stage 0 (PersonaPlexUnifiedForConditionalGeneration, worker_type=ar)
        │
        │ unified2mimi()
        ▼
    Stage 1 (PersonaPlexMimiDecoder, worker_type=generation)

The only cross-stage payload is the accumulated Moshi-audio codebook
tensor, keyed as ``"moshi_audio_codes"`` on ``OmniOutput.multimodal_output``
from stage 0. ``unified2mimi`` flattens that ``[Q, T]`` tensor into the
codebook-major 1-D ``prompt_token_ids`` that ``PersonaPlexMimiDecoder``
consumes.

See ``design/personaplex/03-stage-design.md`` for background, and
``design/personaplex/12-dgxe-findings.md`` §"Implementation strategy" for
the updated dep_q=16 → decode half=8 layering.
"""

from __future__ import annotations

from typing import Any

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

# Number of codebooks the Mimi decoder actually consumes (the Moshi-audio
# half of PersonaPlex's dual-stream output). Must match
# ``PersonaPlexMimiKwargs.num_codebooks_decode``.
_MIMI_DECODE_CODEBOOKS = 8


def unified2mimi(
    stage_list: list[Any],
    engine_input_source: list[int],
    prompt: Any = None,
    requires_multimodal_data: bool = False,
) -> list[Any]:
    """Turn finished stage-0 outputs into ``OmniTokensPrompt`` inputs for Mimi.

    Mirrors ``qwen3_tts.talker2code2wav`` structure. One
    ``OmniTokensPrompt`` per upstream request, containing the flattened
    codec token stream.
    """
    from vllm_omni.inputs.data import OmniTokensPrompt
    from vllm_omni.model_executor.stage_input_processors.qwen3_omni import _validate_stage_inputs

    unified_outputs = _validate_stage_inputs(stage_list, engine_input_source)
    mimi_inputs: list[OmniTokensPrompt] = []

    for request_idx, unified_output in enumerate(unified_outputs):
        if not unified_output.finished:
            # Non-async turn-based MVP: we only feed the Mimi stage once the
            # unified stage has emitted its full response.
            continue

        output = unified_output.outputs[0]
        audio_codes = output.multimodal_output.get("moshi_audio_codes")
        if audio_codes is None:
            logger.warning(
                "PersonaPlex unified2mimi: request %d has no moshi_audio_codes; "
                "emitting empty Mimi prompt.",
                request_idx,
            )
            mimi_inputs.append(
                OmniTokensPrompt(
                    prompt_token_ids=[],
                    multi_modal_data=None,
                )
            )
            continue

        codes = audio_codes
        if not isinstance(codes, torch.Tensor):
            codes = torch.as_tensor(codes)
        codes = codes.to(dtype=torch.long)

        # Stage 0 may have emitted the full dual-stream ``[16, T]`` buffer
        # by mistake during development; defensively slice to the Moshi half
        # if so. The published design contract is that stage 0 emits
        # ``[8, T]`` already.
        if codes.ndim == 2 and codes.shape[0] >= 2 * _MIMI_DECODE_CODEBOOKS:
            logger.debug(
                "PersonaPlex unified2mimi: slicing dual-stream [%d, T] → "
                "Moshi-half [%d, T] for request %d.",
                codes.shape[0], _MIMI_DECODE_CODEBOOKS, request_idx,
            )
            codes = codes[:_MIMI_DECODE_CODEBOOKS, :]

        if codes.ndim != 2:
            logger.error(
                "PersonaPlex unified2mimi: expected 2-D [Q, T] codes, got shape %s. "
                "Dropping request %d.",
                tuple(codes.shape), request_idx,
            )
            continue

        # Flatten codebook-major: [cb0_f0, cb0_f1, ..., cbQ_fT]. Stage 1's
        # ``forward`` reshapes back to ``[Q, T]`` using the same ordering.
        flat = codes.reshape(-1).contiguous().cpu().tolist()

        mimi_inputs.append(
            OmniTokensPrompt(
                prompt_token_ids=flat,
                multi_modal_data=None,
                additional_information={
                    "num_codebooks": int(codes.shape[0]),
                    "num_frames": int(codes.shape[1]),
                },
            )
        )

    return mimi_inputs


__all__ = ["unified2mimi"]
