# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# for now, it suffices to use vLLM's implementation directly
# as this is a user-facing variable, defined here to so that user can directly import LoRAConfig from vllm_omni
#
# ``LoRAConfig`` lives in ``vllm.config.lora`` on newer vLLMs (where
# ``vllm.config`` is a package with submodules) but in the older
# vLLM 0.9.2 shipped by dustynv's JetPack r36.4 base image,
# ``vllm/config.py`` is a single module with ``LoRAConfig`` at the top
# level. Fall back accordingly.
try:
    from vllm.config.lora import LoRAConfig
except ModuleNotFoundError:  # pragma: no cover -- vLLM 0.9.2 path, Jetson Orin only
    from vllm.config import LoRAConfig

__all__ = ["LoRAConfig"]
