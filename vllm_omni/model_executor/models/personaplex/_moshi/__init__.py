"""Vendored NVIDIA ``moshi_personaplex`` sources.

This subpackage holds a frozen copy of the minimum surface we need from
NVIDIA's PersonaPlex fork of ``moshi`` (``LMModel``, ``LMGen``, ``MimiModel``,
loader helpers, and supporting streaming utilities).

**Why vendor?**

PersonaPlex ships a minimal ``config.json`` (``{"model_type": "personaplex",
"version": "7b-v1"}``) and Kyutai-native safetensors key names, so it is not
loadable via HuggingFace ``transformers.MoshiForConditionalGeneration``. NVIDIA
distributes a fork of ``kyutai-labs/moshi`` at
https://github.com/NVIDIA/personaplex that knows how to load the checkpoint.

Rather than take a live pip dependency on that fork (the robot target is
network-disconnected, and upstream may move), we vendor the files we need and
pin the upstream commit in ``NOTICE.txt``. We also strip the ``CUDAGraphed``
wrappers — vLLM-Omni has its own CUDA graph / torch.compile strategy and the
vendored code has to integrate with that instead.

See ``design/personaplex/12-dgxe-findings.md`` for the full rationale.

**Status:** placeholder. The actual vendoring is done in a subsequent commit
once we have dgxe network access to copy the source files; for now this
subpackage is empty so that Python imports of
``vllm_omni.model_executor.models.personaplex`` do not fail during skeleton
review.
"""
