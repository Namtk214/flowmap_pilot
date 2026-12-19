# RUN_LOG — Flow Map Bo8 Pilot (`fmrg20_m0_m7_m10`)

> **Status**: Implementation + Gate G0 CPU tests + isolated CPU dry-run **COMPLETED**.
> **GPU Execution**: **NOT RUN** (local host is CPU-only macOS without CUDA GPU, FLUX.1-dev weights, or HuggingFace token). No synthetic/fabricated numbers are reported as experimental results.

## 1. Pinned References & Upstream Audit

- **Upstream FMRG repository**: `https://github.com/jrrhuang/fmrg.git`
- **Pinned commit (`fmrg.commit`)**: `be485ba40f1d1c163b95ad61112aca6baa13ed22` (working tree clean; untouched).
- **Verified upstream behaviors in `vendor/fmrg/fluxfm_sampler_reward.py`**:
  - `num_steps=16`, `early_stop=4`, `unguided_steps=2`, `sample_mode="flow_map1"`, `resolution=512` executes **J = 3 correction steps** (`i = 0, 1, 2` with lookahead target `0.0`) followed by **2 unguided tail steps** (`t_before_last -> t_before_last/2 -> 0.0`), total **5 NFE** per image (matches upstream README NFE=5).
  - `ImageRewardReward.forward` returns `(2 - rewards).mean()` where `rewards = (mlp(txt_features) - mean) / std`; our `ImageRewardScorer.score_tensor` extracts the raw standardized vector `[B]` directly before mean/sign flip and repeats `[prompt] * B` for multi-image chunks.
  - `reward_consistency_xt` GD branch (`use_adam=False`, `grad_norm_mode="none"`, `num_optim_iters=1`) computes `grad_zt = step_size * grad_min` and updates `z_next = z - dt * (u_step + grad_zt)`, so passing `grad_min = -gR + beta * a * gD` moves `z` along `+dt * step_size * (gR - beta * a * gD)` without double-applying `step_size` or `dt`.
  - Joint block 12 attention hook resolves `transformer.transformer_blocks[12].attn` (0-based index 12 of dual-stream joint blocks, mirroring SatisDive), captures `output[0]` (pre-gate, pre-residual image stream) with zero tensor ops inside the checkpointed block so non-reentrant activation checkpointing (`use_reentrant=False`) recomputes the exact same saved-tensor count, removes the hook immediately after forward, and pools + L2-normalizes in FP32 outside the block.

## 2. Gate G0 Checks Executed Locally (CPU)

Date: `2026-12-19` | Host: macOS CPU (`Python 3.12.2`, `torch 2.8.0`, `numpy 1.26.4`, `scipy 1.13.1`)

| Command | Result | Key Observations |
|---|---|---|
| `python3 -m pip install --no-build-isolation --no-deps -e .` | PASS | Editable install of `flowmap-pilot==0.1.0` without modifying existing conda packages |
| `python3 tests/flowmap_checks.py` | PASS | `PASS: geometry, 100 cross-space checks, Bo8, held-out, SAT, LOO and paired CI` |
| `python3 -m pytest -v` | PASS | **22 passed** (`test_oracle_and_losses`, `test_microbatch_and_sampler`, `test_manifest_and_storage`, `test_metrics_and_report`, `test_cli_end_to_end`) |
| `python3 -m pilot preflight --config configs/pilot.yaml` | PASS (CPU) | Config hash `6796bcee...`, `fmrg.commit` match & clean checkout; reports exact GPU/weight/package blockers for remote server |
| `python3 -m pilot dry-run --config configs/pilot.yaml --device cpu` | PASS | Isolated temp fixture: 20-prompt manifest, 5-step / J=3 schedule, `microbatch=1` vs full-batch max diff `gR=1.56e-7`, `gD=3.84e-9`, 6 groups generated + 6 skipped on resume, locked winners, full report & Gate G1 passed; `runs/fmrg20_m0_m7_m10/` untouched |

### Critical Bug Caught & Fixed During Gate G0
- Running non-reentrant activation checkpointing (`use_reentrant=False`) with pooling/L2-norm executed inside a forward hook registered on `transformer_blocks[12].attn` triggered PyTorch `CheckpointError` (22 saved tensors in forward vs 17 during backward recomputation after hook removal).
- **Fix**: `JointBlock12ImageAttnHook._hook_fn` performs zero tensor operations inside the hook (stores only the reference to `output[0]` after shape/token validation) and performs FP32 mean pooling + L2 normalization outside the checkpointed block in `get_feature()`. Verified `diff gR == 0.0` and `diff gD == 0.0` against uncheckpointed forward.

## 3. Pending GPU Server Stages (Not Yet Run)

1. Provision CUDA GPU machine (~48 GB VRAM recommended for 512² FLUX.1-dev + grad checkpointing) and set up `fmrg_env` from `vendor/fmrg/install.sh` + `dreamsim`, `pyarrow`, `pytest`, `pip install --no-deps -e .`.
2. Authenticate HuggingFace (`HF_TOKEN` / `huggingface-cli login`) with access to `black-forest-labs/FLUX.1-dev` and `yuvalkirstain/pickapic_v2`, and download `flux-flowmap-lora-512`.
3. Run `python -m pilot preflight --config configs/pilot.yaml --check-hub --strict`.
4. Export real Pick-a-Pic v2 train prompts (`python scripts/export_pickapic.py --output data/pickapic_train.jsonl`) and lock real manifest (`python -m pilot manifest --config configs/pilot.yaml --input data/pickapic_train.jsonl`).
5. Execute **Gate G1** (`--limit 2`): `run` -> `validate` -> inspect timing, VRAM, gradients, and visual sheet.
6. Execute **Gate G2** (`--limit 20`): `run` -> `validate` -> `select` (lock winners before held-out) -> `evaluate --resume` -> `report`.
7. Record real GPU timings, costs, hardware specs, and final experimental report path here.
