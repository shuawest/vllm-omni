"""PersonaPlex (NVIDIA / Moshi architecture) model package.

Importing this package has one intentional side effect:
``configuration_personaplex`` registers ``PersonaPlexConfig`` with
HuggingFace's ``AutoConfig`` registry under ``model_type="personaplex"``
so that vLLM's ``ModelConfig`` construction succeeds when pointed at an
``nvidia/personaplex-7b-v1`` checkpoint directory.

We deliberately do NOT import ``personaplex_unified`` or
``personaplex_mimi_decoder`` here — those pull in the ``moshi`` package
and the real model classes, which makes package import heavy and would
break CPU-only unit tests that don't have ``moshi`` installed.
"""

from __future__ import annotations

# Side effect: registers PersonaPlexConfig with transformers.AutoConfig.
from . import configuration_personaplex  # noqa: F401
