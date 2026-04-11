"""Configuration for NVIDIA PersonaPlex-7B-v1.

PersonaPlex ships a minimal ``config.json`` of the form::

    {"model_type": "personaplex", "version": "7b-v1"}

so all architectural constants live in code rather than in the HF config.
The defaults below mirror the ``_lm_kwargs`` dict in NVIDIA's
``moshi_personaplex/moshi/models/loaders.py`` (with ``dep_q`` overridden to
16 to match the dual-stream checkpoint actually shipped at
``nvidia/personaplex-7b-v1``).

See ``design/personaplex/12-dgxe-findings.md`` for the full reality check.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from transformers import PretrainedConfig


@dataclass
class PersonaPlexLMKwargs:
    """Mirror of NVIDIA's ``_lm_kwargs``, authoritative for v1."""

    # Main temporal transformer ("Helium").
    dim: int = 4096
    num_heads: int = 32
    num_layers: int = 32
    hidden_scale: float = 4.125
    context: int = 3000
    gating: str = "silu"
    norm: str = "rms_norm_f32"
    positional_embedding: str = "rope"

    # Text stream.
    text_card: int = 32000
    existing_text_padding_id: int = 3

    # Audio codebooks. PersonaPlex is dual-stream:
    #   rows [0..7]  → Moshi output audio
    #   rows [8..15] → user input audio
    n_q: int = 16
    dep_q: int = 16
    card: int = 2048
    AUDIO_TOKENS_PER_STREAM: int = 8

    # Depth decoder ("Depformer"). weights_per_step=True means each of the
    # ``dep_q`` codebook positions has its own copy of the 6-layer transformer.
    depformer_dim: int = 1024
    depformer_num_heads: int = 16
    depformer_num_layers: int = 6
    depformer_multi_linear: bool = True
    depformer_weights_per_step: bool = True

    # 17 delay entries: 1 text + 16 audio. First audio row of each stream
    # has delay 0 (aligned with the text row); the rest are delayed by 1 frame.
    delays: tuple[int, ...] = field(
        default_factory=lambda: (
            0,  # text
            0,
            1,
            1,
            1,
            1,
            1,
            1,
            1,  # moshi audio stream (8 codebooks)
            0,
            1,
            1,
            1,
            1,
            1,
            1,
            1,  # user audio stream  (8 codebooks)
        )
    )

    @property
    def num_codebooks(self) -> int:
        """Total rows in the per-frame cache (text + all audio codebooks)."""
        return self.n_q + 1  # +1 for the text row

    @property
    def max_delay(self) -> int:
        return max(self.delays)


@dataclass
class PersonaPlexMimiKwargs:
    """Mimi codec hyperparameters used by PersonaPlex.

    NVIDIA's ``get_mimi`` calls ``model.set_num_codebooks(8)`` after load, so
    the decoder only consumes the 8 Moshi-audio codebooks at inference time.
    The encoder (used for user audio and voice prompts) still exposes all
    16.
    """

    sample_rate: int = 24_000
    frame_rate: float = 12.5  # → 80 ms per frame
    num_codebooks_decode: int = 8
    num_codebooks_total: int = 16
    codebook_size: int = 2048
    # Bytes per Mimi codec frame at inference: 1 frame × 8 codebooks × int64.
    bytes_per_frame: int = 8 * 8


class PersonaPlexConfig(PretrainedConfig):
    """Top-level PersonaPlex configuration.

    Subclassing ``PretrainedConfig`` so that vLLM / vllm-omni's model-loading
    machinery (which expects ``hf_config`` to be a ``PretrainedConfig``) works
    transparently. All substantive fields are delegated to the dataclasses
    above; this class exists mostly to wire the right defaults and to expose
    a ``model_type`` string that matches the shipped checkpoint.
    """

    model_type = "personaplex"

    # Expose sampling defaults at the config level so they round-trip through
    # ``stage_configs/personaplex.yaml`` without a second place to store them.
    _sampling_defaults = {
        "audio_temperature": 0.8,
        "audio_top_k": 250,
        "text_temperature": 0.7,
        "text_top_k": 25,
    }

    def __init__(
        self,
        *,
        lm_kwargs: dict | PersonaPlexLMKwargs | None = None,
        mimi_kwargs: dict | PersonaPlexMimiKwargs | None = None,
        version: str = "7b-v1",
        **kwargs,
    ):
        if isinstance(lm_kwargs, dict):
            lm_kwargs = PersonaPlexLMKwargs(**lm_kwargs)
        if isinstance(mimi_kwargs, dict):
            mimi_kwargs = PersonaPlexMimiKwargs(**mimi_kwargs)
        self.lm_kwargs: PersonaPlexLMKwargs = lm_kwargs or PersonaPlexLMKwargs()
        self.mimi_kwargs: PersonaPlexMimiKwargs = mimi_kwargs or PersonaPlexMimiKwargs()
        self.version = version

        # Mirror a couple of fields onto the top level so ``hf_config.hidden_size``
        # etc. still answer the obvious question without having to reach into
        # ``lm_kwargs`` every time.
        self.hidden_size = self.lm_kwargs.dim
        self.num_attention_heads = self.lm_kwargs.num_heads
        self.num_hidden_layers = self.lm_kwargs.num_layers
        self.vocab_size = self.lm_kwargs.text_card
        # ``lm_kwargs.context`` (=3000) is Helium's *training* context length
        # in frames. At inference PersonaPlex only ever drives ~750 frames
        # (60 s @ 12.5 Hz), so RoPE positions stay far below 3000. vLLM's
        # ``ModelConfig`` validator compares ``max_model_len`` (the stage
        # yaml's *token* budget, 16384 for stage 0 / 24576 for stage 1 mimi)
        # against ``max_position_embeddings``, which conflates two different
        # things for a custom codec/AR model like this one. Expose a
        # deliberately large upper bound so the validator passes; the real
        # architectural limit is still enforced by ``lm_kwargs.context``.
        self.max_position_embeddings = 32768
        self.num_codebooks = self.lm_kwargs.num_codebooks

        super().__init__(**kwargs)

    # Convenience accessors -------------------------------------------------

    @property
    def dep_q(self) -> int:
        return self.lm_kwargs.dep_q

    @property
    def audio_tokens_per_stream(self) -> int:
        return self.lm_kwargs.AUDIO_TOKENS_PER_STREAM

    @property
    def text_card(self) -> int:
        return self.lm_kwargs.text_card

    @property
    def audio_card(self) -> int:
        return self.lm_kwargs.card

    @property
    def frame_rate_hz(self) -> float:
        return self.mimi_kwargs.frame_rate

    @property
    def sample_rate(self) -> int:
        return self.mimi_kwargs.sample_rate

    # -- Serialization ------------------------------------------------------
    #
    # ``PretrainedConfig.to_dict`` / ``to_json_string`` iterates over
    # ``self.__dict__`` and JSON-encodes each value. Our ``lm_kwargs`` and
    # ``mimi_kwargs`` hold dataclass instances, which ``json.dumps`` does not
    # know how to serialize. vLLM's ``ModelConfig`` pipeline calls
    # ``to_json_string`` via ``__repr__`` right after ``from_pretrained``,
    # so without this override the AsyncOmniEngine orchestrator fails with:
    #
    #     TypeError: Object of type PersonaPlexLMKwargs is not JSON serializable
    #
    # Unwrap the dataclasses to plain dicts on the way out; keep the dataclass
    # types live on the actual attributes so downstream code can still read
    # ``hf_config.lm_kwargs.dep_q`` without a dict lookup.
    def to_dict(self) -> dict:
        import dataclasses as _dc

        out = super().to_dict()
        lm = out.get("lm_kwargs")
        if _dc.is_dataclass(lm):
            out["lm_kwargs"] = _dc.asdict(lm)
        mimi = out.get("mimi_kwargs")
        if _dc.is_dataclass(mimi):
            out["mimi_kwargs"] = _dc.asdict(mimi)
        # ``delays`` round-trips as a tuple inside ``asdict``; JSON wants a list.
        if isinstance(out.get("lm_kwargs"), dict):
            delays = out["lm_kwargs"].get("delays")
            if isinstance(delays, tuple):
                out["lm_kwargs"]["delays"] = list(delays)
        return out


__all__ = [
    "PersonaPlexConfig",
    "PersonaPlexLMKwargs",
    "PersonaPlexMimiKwargs",
]


# Register PersonaPlexConfig with HuggingFace's AutoConfig registry so that
# ``transformers.AutoConfig.from_pretrained(snapshot_dir)`` succeeds when the
# checkpoint's ``config.json`` contains ``{"model_type": "personaplex"}``.
#
# vLLM's ``ModelConfig`` constructor goes through ``AutoConfig.from_pretrained``
# early in the stage-worker subprocess bring-up, so without this registration
# the AsyncOmniEngine boot fails with:
#
#     ValueError: The checkpoint you are trying to load has model type
#     `personaplex` but Transformers does not recognize this architecture.
#
# ``AutoConfig.register`` is idempotent as long as the class object is the
# same; we wrap in a try/except so re-imports (e.g. in pytest sessions)
# don't raise on the second registration.
try:  # pragma: no cover -- trivial import-time side effect
    from transformers import AutoConfig as _HFAutoConfig

    _HFAutoConfig.register("personaplex", PersonaPlexConfig, exist_ok=True)
except Exception:
    # A failure here is non-fatal for unit tests that don't boot the
    # AsyncOmniEngine and construct ``PersonaPlexConfig`` directly.
    pass
