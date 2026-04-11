#!/bin/bash
# Run the minimal PersonaPlex FastAPI server inside the Orin container.
#
# Mirrors the env setup of ``run_orin_arena_nograph.sh`` (the live-forward
# sanity runner) — same HF cache mount, same moshi bind-mount, same
# vllm_omni patches bind-mount, same PYTORCH_CUDA_ALLOC_CONF /
# CUBLAS_WORKSPACE_CONFIG / NO_CUDA_GRAPH envs that the preseed path was
# tuned against. If you change the envs here, change them there too.
#
# Usage (from orinw)::
#
#   bash /tmp/run_orin_serve.sh
#
# Then from your Mac::
#
#   curl -s http://orinw:8091/healthz | jq .
#   curl -s -X POST http://orinw:8091/v1/audio/generate \
#        -H 'Content-Type: application/json' \
#        -d '{"num_frames": 40}' \
#        -o /tmp/personaplex.wav
#
# Or open http://orinw:8091/ in a browser.

set -euo pipefail

PORT="${PORT:-8091}"

# ``-it`` intentionally omitted so this script is safe to launch via
# ``nohup`` / ``systemd`` / detached SSH sessions. Attach interactively
# with ``docker attach personaplex-serve`` if you need stdin.
docker run --rm \
  --runtime nvidia \
  --name personaplex-serve \
  -p "${PORT}:${PORT}" \
  -e CUBLAS_WORKSPACE_CONFIG=:16:8 \
  -e PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-garbage_collection_threshold:0.95}" \
  -e NO_CUDA_GRAPH=1 \
  -e CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-0}" \
  -e HF_HOME=/data/models/huggingface \
  -e TRANSFORMERS_CACHE=/data/models/huggingface \
  -e PERSONAPLEX_DEVICE=cuda \
  -v "${HOME}/.cache/huggingface:/data/models/huggingface" \
  -v "${HOME}/personaplex_moshi/moshi:/opt/venv/lib/python3.12/site-packages/moshi" \
  -v "${HOME}/vllm_omni_patches/vllm_omni:/opt/venv/lib/python3.12/site-packages/vllm_omni:ro" \
  -v "${HOME}/vllm_omni_patches/design_scripts:/opt/design_scripts:ro" \
  --entrypoint python3 \
  ghcr.io/shuawest/vllm-omni-orin:latest \
  /opt/design_scripts/serve_personaplex_minimal.py \
    --host 0.0.0.0 --port "${PORT}"
