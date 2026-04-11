# 11 — Work breakdown

This is the ordered checklist that turns the rest of the design docs into
commits on `feat/personaplex-mvp`. Each numbered item is intended to be one
focused commit on the fork.

The status column tracks where we are; update it as work progresses.

| #  | Step                                                                                  | Where it lives                                              | Status |
|----|----------------------------------------------------------------------------------------|-------------------------------------------------------------|--------|
| 0  | Create `feat/personaplex-mvp` branch on `shuawest/vllm-omni`.                          | (branch only)                                               | done   |
| 1  | Land this design doc set under `design/personaplex/`.                                   | `design/personaplex/*.md`                                   | done   |
| 2  | Clone the fork on `dgxe`, install dev environment, run smoke tests.                     | `dgxe:~/dev/repos/vllm-omni`                                | done   |
| 3  | **dgxe reality check.** Inspect PersonaPlex config/checkpoint/LMModel. Record findings in `12-dgxe-findings.md` and add correction banners to docs 01/02/04/05/06. | `design/personaplex/12-dgxe-findings.md`                    | done    |
| 4  | ~~Sanity-test stock `MoshiForConditionalGeneration`~~ — **dropped.** PersonaPlex is not HF-compatible; stock Moshi sanity is not on the critical path. | —                                                           | dropped |
| 5  | Sanity-test PersonaPlex end-to-end via **NVIDIA's own offline script** on `dgxe` (`python -m moshi.offline`). Capture reference WAV. | `dgxe:~/personaplex/`                                       | pending |
| 5a | Vendor `moshi_personaplex` sources (`lm.py`, `loaders.py`, `compression.py`, streaming utils) into `vllm_omni/model_executor/models/personaplex/_moshi/` with `NOTICE.txt`. | `models/personaplex/_moshi/`                                | pending |
| 6  | Skeleton `personaplex/` model package + registry entry + `configuration_personaplex.py` dataclass. No real `forward()`. | `vllm_omni/model_executor/models/personaplex/`              | pending |
| 7  | Implement `PersonaPlexMimiDecoder` (wraps vendored `_moshi.compression.MimiModel`) and a one-stage scratch YAML. Load from separate `tokenizer-*.safetensors`. | `personaplex_mimi_decoder.py`, `stage_configs/personaplex_mimi_only.yaml` (scratch) | pending |
| 8  | Test Mimi-only stage by feeding hand-crafted codec tensors.                            | `tests/e2e/offline_inference/test_personaplex_mimi.py`      | pending |
| 9  | Implement unified stage prefill (`_embed_frames`, prefill `forward()`).                | `personaplex_unified.py`                                    | pending |
| 10 | Numerical parity test: unified prefill vs **NVIDIA `LMModel.forward_embeddings`** on a fixed input. | `tests/e2e/offline_inference/test_personaplex_unified_prefill.py` | pending |
| 11 | Implement `_run_depth_decoder` (16-step loop via `LMModel.forward_depformer`) + single-step decode. | `personaplex_unified.py`                                    | pending |
| 12 | Numerical parity test: unified single-step decode vs **NVIDIA `LMGen.step`** on same seed. | same test file                                              | pending |
| 13 | Implement `get_input_embeddings` audio-feedback path. Multi-step decode parity test.   | `personaplex_unified.py`                                    | pending |
| 14 | Stage transition processor `unified2mimi`, full two-stage YAML.                        | `stage_input_processors/personaplex.py`, `stage_configs/personaplex.yaml` | pending |
| 15 | Offline example `examples/offline_inference/personaplex/end2end.py` (bf16, dgxe).       | `examples/offline_inference/personaplex/`                   | pending |
| 16 | Add tiny-config CI test for the fork's CI.                                              | `tests/e2e/offline_inference/test_personaplex.py`           | pending |
| 17 | Documentation: add `docs/user_guide/examples/offline_inference/personaplex.md` and update `docs/models/supported_models.md`. | `docs/`                                                      | pending |
| 18 | Tier-2 (int8) quantization config. Re-run end-to-end on dgxe.                           | `stage_configs/personaplex_int8.yaml`                       | pending |
| 19 | Tier-3 (int4 / AWQ) quantization config. Re-run end-to-end on dgxe.                     | `stage_configs/personaplex_int4.yaml`                       | pending |
| 20 | Cross-host: install on Orin Nano, run int4 e2e example, capture metrics.                | (orin nano)                                                 | pending |
| 21 | Stretch: text transcript output alongside audio.                                        | `personaplex_unified.py`                                    | stretch |
| 22 | Stretch: add a recipe under `vllm-project/recipes/NVIDIA/PersonaPlex.md` (mirror only). | (separate repo, fork)                                       | stretch |

## Commit-message conventions

vllm-omni follows a `[Tag] Title` style. The recent log shows examples like
`[Feature]: support Flux.2-dev CFG-Parallel`, `[Bugfix] restore legacy stage
config precedence`, `[Model] Support Qwen3-TTS model series`. We'll use:

- `[Design] PersonaPlex initial design plan` — for the design doc landing.
- `[Model] PersonaPlex (Moshi) skeleton + registry` — for the skeleton commit.
- `[Model] PersonaPlex Mimi decoder stage` — etc.

Keep commits small enough that any one of them is a sensible PR-sized chunk
should we decide to upstream later (we're not, but the hygiene is free).

## Branch / PR strategy on the fork

- All work on `feat/personaplex-mvp`.
- Push frequently to `origin/feat/personaplex-mvp` so dgxe can pull.
- **Do not** open PRs to `vllm-project/vllm-omni`. The fork is the deploy
  surface for now.
- Tag a release on the fork (`v-personaplex-mvp-0.1`) once Phase 1 is shipped
  on Orin Nano, so the robot has a stable rollback point.
