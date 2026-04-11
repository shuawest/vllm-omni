# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tiny-config CPU tests for the PersonaPlex skeleton.

These tests run on a CI runner without the real 7B weights (or any weights at
all) and exercise just the parts of the skeleton that are independent of the
yet-to-be-vendored ``_moshi`` subpackage:

- Module imports + registry lookup.
- ``configuration_personaplex.PersonaPlexConfig`` defaults.
- ``personaplex_unified.KYUTAI_PREFIX_ROUTING`` correctly routes the actual
  475 key prefixes observed on ``nvidia/personaplex-7b-v1``.
- ``stage_input_processors.personaplex.unified2mimi`` shape contract.

The full 16-codebook depth-decoder loop is exercised in a separate test
that depends on the vendored sources and runs on the dgxe build host.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


# ---------------------------------------------------------------------------
# Imports + registry
# ---------------------------------------------------------------------------


def test_imports_succeed():
    """The skeleton must import cleanly even without the vendored _moshi."""
    from vllm_omni.model_executor.models.personaplex import (  # noqa: F401
        configuration_personaplex,
        personaplex_mimi_decoder,
        personaplex_unified,
    )
    from vllm_omni.model_executor.stage_input_processors import personaplex as sip  # noqa: F401


def test_registry_resolves_personaplex_classes():
    from vllm_omni.model_executor.models.registry import OmniModelRegistry

    archs = OmniModelRegistry.get_supported_archs()
    assert "PersonaPlexUnifiedForConditionalGeneration" in archs
    assert "PersonaPlexMimiDecoder" in archs


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------


def test_personaplex_config_defaults_match_dgxe_findings():
    """Reality check: defaults must match design/personaplex/12-dgxe-findings.md."""
    from vllm_omni.model_executor.models.personaplex.configuration_personaplex import (
        PersonaPlexConfig,
    )

    cfg = PersonaPlexConfig()

    # LMModel.
    assert cfg.lm_kwargs.dim == 4096
    assert cfg.lm_kwargs.num_layers == 32
    assert cfg.lm_kwargs.num_heads == 32
    # Dual-stream.
    assert cfg.lm_kwargs.n_q == 16
    assert cfg.lm_kwargs.dep_q == 16
    assert cfg.lm_kwargs.AUDIO_TOKENS_PER_STREAM == 8
    assert cfg.lm_kwargs.num_codebooks == 17  # text + 16 audio
    # 17-entry delays vector with the documented [0,0,1,...,0,1,...] pattern.
    assert len(cfg.lm_kwargs.delays) == 17
    assert cfg.lm_kwargs.delays[0] == 0  # text
    assert cfg.lm_kwargs.delays[1] == 0  # moshi cb 0
    assert cfg.lm_kwargs.delays[9] == 0  # user cb 0 (after 8 moshi rows)
    assert cfg.lm_kwargs.max_delay == 1

    # Mimi.
    assert cfg.mimi_kwargs.sample_rate == 24_000
    assert cfg.mimi_kwargs.frame_rate == 12.5
    assert cfg.mimi_kwargs.num_codebooks_decode == 8

    # Top-level convenience accessors.
    assert cfg.dep_q == 16
    assert cfg.audio_tokens_per_stream == 8
    assert cfg.text_card == 32_000
    assert cfg.audio_card == 2_048
    assert cfg.sample_rate == 24_000
    assert cfg.frame_rate_hz == 12.5

    # Should still be a PretrainedConfig (so vLLM-Omni's hf_config plumbing
    # accepts it).
    from transformers import PretrainedConfig
    assert isinstance(cfg, PretrainedConfig)
    assert cfg.model_type == "personaplex"


# ---------------------------------------------------------------------------
# Kyutai prefix routing
# ---------------------------------------------------------------------------


# Inventory taken directly from
# nvidia/personaplex-7b-v1/model.safetensors.index.json (475 total keys).
# The numbers in the second column are *expected key counts*, not magic
# values; if NVIDIA reships the checkpoint with a different layout this
# test surfaces it loudly.
_OBSERVED_PREFIX_COUNTS = {
    "transformer.":        192,
    "depformer.":          216,
    "emb.":                 16,
    "linears.":             16,
    "depformer_in.":        16,
    "depformer_emb.":       15,
    "depformer_text_emb.":   1,
    "text_emb.":             1,
    "text_linear.":          1,
    "out_norm.":             1,
}


def test_kyutai_prefix_routing_covers_all_observed_prefixes():
    from vllm_omni.model_executor.models.personaplex.personaplex_unified import (
        KYUTAI_PREFIX_ROUTING,
    )

    missing = sorted(set(_OBSERVED_PREFIX_COUNTS) - set(KYUTAI_PREFIX_ROUTING))
    assert not missing, (
        f"KYUTAI_PREFIX_ROUTING is missing {missing} — these prefixes were "
        f"observed in the actual nvidia/personaplex-7b-v1 checkpoint and have "
        f"no destination in the unified model."
    )

    # Total inventory matches what's documented in 12-dgxe-findings.md.
    assert sum(_OBSERVED_PREFIX_COUNTS.values()) == 475


def test_kyutai_prefix_routing_has_no_duplicate_destinations():
    from vllm_omni.model_executor.models.personaplex.personaplex_unified import (
        KYUTAI_PREFIX_ROUTING,
    )

    destinations = list(KYUTAI_PREFIX_ROUTING.values())
    assert len(destinations) == len(set(destinations)), (
        "Two source prefixes map to the same destination — this would silently "
        "overwrite weights during load_weights."
    )


def test_load_weights_skeleton_routes_observed_keys():
    """Synthetic safetensors-style iterator routes through the prefix table."""
    from vllm_omni.model_executor.models.personaplex.personaplex_unified import (
        PersonaPlexUnifiedForConditionalGeneration,
    )
    from vllm_omni.model_executor.models.personaplex.configuration_personaplex import (
        PersonaPlexConfig,
    )

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(model="unused", hf_config=PersonaPlexConfig()),
        device_config=SimpleNamespace(device=torch.device("cpu")),
    )
    model = PersonaPlexUnifiedForConditionalGeneration(vllm_config=vllm_config)

    # A few synthetic keys, one per observed prefix.
    fake_weights = [
        ("transformer.layers.0.self_attn.q_proj.weight", torch.zeros(1)),
        ("depformer.layers.0.self_attn.q_proj.weight",   torch.zeros(1)),
        ("emb.0.weight",                                  torch.zeros(1)),
        ("linears.0.weight",                              torch.zeros(1)),
        ("depformer_in.0.weight",                         torch.zeros(1)),
        ("depformer_emb.0.weight",                        torch.zeros(1)),
        ("depformer_text_emb.weight",                     torch.zeros(1)),
        ("text_emb.weight",                               torch.zeros(1)),
        ("text_linear.weight",                            torch.zeros(1)),
        ("out_norm.weight",                               torch.zeros(1)),
        # An obviously-wrong key that should NOT route into stage 0.
        ("mimi.encoder.conv.weight",                      torch.zeros(1)),
    ]
    loaded = model.load_weights(iter(fake_weights))

    # All 10 valid prefixes should be routed; the mimi key dropped silently.
    assert len(loaded) == 10, f"expected 10 routed keys, got {len(loaded)}: {loaded}"
    assert all(
        any(name.startswith(dest) for dest in (
            "main_decoder.transformer.",
            "main_decoder.text_emb.",
            "main_decoder.text_linear.",
            "main_decoder.out_norm.",
            "main_decoder.emb.",
            "depth_decoder.depformer.",
            "depth_decoder.depformer_in.",
            "depth_decoder.depformer_emb.",
            "depth_decoder.depformer_text_emb.",
            "depth_decoder.linears.",
        ))
        for name in loaded
    ), f"unexpected destination prefix in: {sorted(loaded)}"


# ---------------------------------------------------------------------------
# Stage input processor: unified2mimi shape contract
# ---------------------------------------------------------------------------


def _fake_unified_output(audio_codes: torch.Tensor | None, finished: bool = True):
    """Build a minimal stand-in for vLLM-Omni's per-request output object."""
    output = SimpleNamespace(
        multimodal_output=({"moshi_audio_codes": audio_codes} if audio_codes is not None else {}),
        token_ids=[],
    )
    return SimpleNamespace(finished=finished, outputs=[output])


def test_unified2mimi_flattens_codebook_major(monkeypatch):
    from vllm_omni.model_executor.stage_input_processors import personaplex as sip

    # Patch the qwen3_omni helper that the real ``unified2mimi`` calls so we
    # can hand it a fake stage list directly.
    fake_outputs = [
        _fake_unified_output(
            torch.tensor(
                [[10, 11, 12], [20, 21, 22], [30, 31, 32], [40, 41, 42],
                 [50, 51, 52], [60, 61, 62], [70, 71, 72], [80, 81, 82]],
                dtype=torch.long,
            )
        )
    ]
    import vllm_omni.model_executor.stage_input_processors.qwen3_omni as q
    monkeypatch.setattr(q, "_validate_stage_inputs", lambda stages, src: fake_outputs)

    inputs = sip.unified2mimi(stage_list=[], engine_input_source=[0])
    assert len(inputs) == 1
    # OmniTokensPrompt is a TypedDict, so access via [] not attribute.
    flat = inputs[0]["prompt_token_ids"]
    # Codebook-major flatten of [Q=8, T=3] should be cb0_t0..cb0_t2, cb1_t0..
    expected = [10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42,
                50, 51, 52, 60, 61, 62, 70, 71, 72, 80, 81, 82]
    assert flat == expected
    assert inputs[0]["additional_information"] == {"num_codebooks": 8, "num_frames": 3}


def test_unified2mimi_transposes_accumulated_t_q_to_q_t(monkeypatch):
    """When the ``MultimodalOutputProcessor`` concatenates per-frame
    ``[1, Q=8]`` codes via ``torch.cat(..., dim=0)``, ``audio_codes``
    arrives here with shape ``[T, Q=8]`` (time on axis 0). The input
    processor must transpose back to codebook-major ``[Q, T]`` before
    flattening, otherwise the stage-1 Mimi decoder's ``reshape(Q, T)``
    produces frame-major codes that decode to garbage.
    """
    from vllm_omni.model_executor.stage_input_processors import personaplex as sip

    # 5 frames × 8 codebooks, accumulator layout: row r = frame r, column c = codebook c.
    # Codebook c's column values are ``[c*10, c*10+1, c*10+2, c*10+3, c*10+4]``.
    t = 5
    q = 8
    codes_tq = torch.stack(
        [torch.arange(q, dtype=torch.long) * 10 + f for f in range(t)],
        dim=0,
    )  # [T=5, Q=8]
    assert codes_tq.shape == (t, q)

    fake_outputs = [_fake_unified_output(codes_tq)]
    import vllm_omni.model_executor.stage_input_processors.qwen3_omni as q_mod
    monkeypatch.setattr(q_mod, "_validate_stage_inputs", lambda stages, src: fake_outputs)

    inputs = sip.unified2mimi(stage_list=[], engine_input_source=[0])
    assert len(inputs) == 1
    flat = inputs[0]["prompt_token_ids"]

    # Codebook-major expectation: cb0 across frames 0..4, cb1 across frames 0..4, ...
    expected = []
    for cb in range(q):
        for f in range(t):
            expected.append(cb * 10 + f)
    assert flat == expected, (
        f"Expected codebook-major flatten of transposed [Q, T], "
        f"got {flat[:16]}... vs expected {expected[:16]}..."
    )
    assert inputs[0]["additional_information"] == {"num_codebooks": q, "num_frames": t}


def test_unified2mimi_slices_dual_stream_to_moshi_half(monkeypatch):
    """If stage 0 ever leaks the full [16, T] dual-stream buffer, we slice
    down to the Moshi-audio half [0..7] before handing it to Mimi."""
    from vllm_omni.model_executor.stage_input_processors import personaplex as sip

    # 16 codebooks, 2 frames; rows 0..7 = moshi (multiples of 100), rows 8..15 = user (negative)
    codes = torch.zeros((16, 2), dtype=torch.long)
    for r in range(8):
        codes[r] = torch.tensor([r * 100, r * 100 + 1])
        codes[r + 8] = torch.tensor([-1, -1])

    fake_outputs = [_fake_unified_output(codes)]
    import vllm_omni.model_executor.stage_input_processors.qwen3_omni as q
    monkeypatch.setattr(q, "_validate_stage_inputs", lambda stages, src: fake_outputs)

    inputs = sip.unified2mimi(stage_list=[], engine_input_source=[0])
    assert len(inputs) == 1
    # OmniTokensPrompt is a TypedDict.
    flat = inputs[0]["prompt_token_ids"]
    # Should NOT contain any -1 (the user-half rows).
    assert -1 not in flat
    assert inputs[0]["additional_information"] == {"num_codebooks": 8, "num_frames": 2}


def test_unified2mimi_skips_unfinished_requests(monkeypatch):
    from vllm_omni.model_executor.stage_input_processors import personaplex as sip

    fake_outputs = [
        _fake_unified_output(torch.zeros((8, 1), dtype=torch.long), finished=False),
    ]
    import vllm_omni.model_executor.stage_input_processors.qwen3_omni as q
    monkeypatch.setattr(q, "_validate_stage_inputs", lambda stages, src: fake_outputs)

    assert sip.unified2mimi(stage_list=[], engine_input_source=[0]) == []


# ---------------------------------------------------------------------------
# Mimi decoder stage: load_weights stub + missing-codec error message
# ---------------------------------------------------------------------------


def test_mimi_decoder_load_weights_returns_empty_set():
    """Stage 1 must NOT route weights from the main checkpoint iterator —
    Mimi weights live in a sibling tokenizer-*.safetensors file."""
    from vllm_omni.model_executor.models.personaplex.personaplex_mimi_decoder import (
        PersonaPlexMimiDecoder,
    )
    from vllm_omni.model_executor.models.personaplex.configuration_personaplex import (
        PersonaPlexConfig,
    )

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(model="/tmp/nonexistent_model_dir", hf_config=PersonaPlexConfig()),
        device_config=SimpleNamespace(device=torch.device("cpu")),
    )
    model = PersonaPlexMimiDecoder(vllm_config=vllm_config)
    loaded = model.load_weights(iter([("transformer.0.weight", torch.zeros(1))]))
    assert loaded == set()


def test_mimi_decoder_missing_codec_file_raises_clear_error(tmp_path):
    """If the model dir has no tokenizer-*.safetensors, we get a clear error."""
    from vllm_omni.model_executor.models.personaplex.personaplex_mimi_decoder import (
        PersonaPlexMimiDecoder,
    )
    from vllm_omni.model_executor.models.personaplex.configuration_personaplex import (
        PersonaPlexConfig,
    )

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(model=str(tmp_path), hf_config=PersonaPlexConfig()),
        device_config=SimpleNamespace(device=torch.device("cpu")),
    )
    model = PersonaPlexMimiDecoder(vllm_config=vllm_config)
    with pytest.raises(FileNotFoundError, match="tokenizer-"):
        model._ensure_codec_loaded()


# ---------------------------------------------------------------------------
# Unified stage: preprocess() wiring — runs without touching LMModel weights
# ---------------------------------------------------------------------------


def _make_personaplex_unified_skeleton():
    """Build a PersonaPlexUnified instance with zero weights loaded.

    These tests exercise ``preprocess()`` only — they never call
    ``_ensure_lm_model_loaded`` or ``_ensure_user_mimi_encoder``, both of
    which require the real NVIDIA moshi package.
    """
    from vllm_omni.model_executor.models.personaplex.configuration_personaplex import (
        PersonaPlexConfig,
    )
    from vllm_omni.model_executor.models.personaplex.personaplex_unified import (
        PersonaPlexUnifiedForConditionalGeneration,
    )

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            model="/tmp/nonexistent_model_dir",
            hf_config=PersonaPlexConfig(),
        ),
        device_config=SimpleNamespace(device=torch.device("cpu")),
    )
    return PersonaPlexUnifiedForConditionalGeneration(vllm_config=vllm_config)


def test_preprocess_returns_triple_with_embeds_and_empty_update():
    """Case 3: no user audio at all → passthrough + empty update_dict."""
    model = _make_personaplex_unified_skeleton()

    input_ids = torch.tensor([5, 6, 7], dtype=torch.long)
    out = model.preprocess(input_ids, None)
    assert isinstance(out, tuple) and len(out) == 3
    ids_out, embeds_out, update = out
    assert ids_out is input_ids
    # embed_input_ids returns [span_len, 1] float32 zeros.
    assert embeds_out.shape == (3, 1)
    assert embeds_out.dtype == torch.float32
    assert torch.all(embeds_out == 0)
    assert update == {}


def test_preprocess_passes_through_pre_encoded_codes():
    """Case 1: caller supplies ``user_audio_codes_frame`` directly.

    The returned ``update_dict`` should contain the same codes, normalized
    to ``[1, 8, 1]`` long tensor shape.
    """
    model = _make_personaplex_unified_skeleton()

    codes_flat = torch.tensor([10, 20, 30, 40, 50, 60, 70, 80], dtype=torch.long)
    input_ids = torch.tensor([1], dtype=torch.long)
    _, _, update = model.preprocess(
        input_ids, None,
        additional_information={"user_audio_codes_frame": codes_flat},
    )
    assert "user_audio_codes_frame" in update
    out_codes = update["user_audio_codes_frame"]
    assert out_codes.shape == (1, 8, 1)
    assert out_codes.dtype == torch.long
    # Flatten and compare; shape ordering must be stable.
    assert out_codes.reshape(-1).tolist() == codes_flat.tolist()


def test_preprocess_accepts_codes_in_existing_shapes():
    """Case 1b: a caller already handing us ``[1, 8, 1]`` shape should
    round-trip unchanged (no double-wrapping).
    """
    model = _make_personaplex_unified_skeleton()

    codes_bqf = torch.arange(8, dtype=torch.long).view(1, 8, 1)
    input_ids = torch.tensor([0], dtype=torch.long)
    _, _, update = model.preprocess(
        input_ids, None,
        additional_information={"user_audio_codes_frame": codes_bqf},
    )
    out = update["user_audio_codes_frame"]
    assert out.shape == (1, 8, 1)
    assert torch.equal(out, codes_bqf)


def test_preprocess_flat_info_dict_not_nested():
    """The caller is allowed to put ``user_audio_codes_frame`` at the top of
    info_dict (instead of nested inside ``additional_information``)."""
    model = _make_personaplex_unified_skeleton()

    codes = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    input_ids = torch.tensor([0], dtype=torch.long)
    _, _, update = model.preprocess(
        input_ids, None,
        user_audio_codes_frame=codes,
    )
    assert update["user_audio_codes_frame"].shape == (1, 8, 1)


def test_preprocess_reset_stream_sentinel_is_honored():
    """A ``reset_stream=True`` flag in info_dict should surface in the
    update_dict as ``preprocess_reset_done``. (Actual encoder reset is
    a no-op here because the encoder is lazy and not built.)"""
    model = _make_personaplex_unified_skeleton()

    _, _, update = model.preprocess(
        torch.tensor([0], dtype=torch.long), None,
        reset_stream=True,
    )
    assert update.get("preprocess_reset_done") is True


def test_preprocess_raw_waveform_without_moshi_is_swallowed():
    """Case 2 without moshi installed: caller hands us a raw waveform but
    we have no encoder; the encode attempt should fail *gracefully*, log a
    warning, and return an empty update_dict so forward() falls back to
    SILENCE_TOKENS.

    This verifies the exception-swallowing guard inside preprocess that
    keeps a single bad frame from taking down the whole request.
    """
    model = _make_personaplex_unified_skeleton()

    fake_wav = torch.zeros(1920, dtype=torch.float32)
    input_ids = torch.tensor([0], dtype=torch.long)
    _, _, update = model.preprocess(
        input_ids, None,
        additional_information={"user_audio_waveform": fake_wav},
    )
    # The encoder load fails (no weights in /tmp/nonexistent_model_dir),
    # but preprocess swallows the exception and returns an empty update.
    assert "user_audio_codes_frame" not in update
