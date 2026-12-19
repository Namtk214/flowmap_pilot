# RUN_LOG — Flow Map Bo8 Pilot (`fmrg20_m0_m7_m10`)

> **Status**: **100% COMPLETED** — Gate G0 (CPU & CUDA), Gate G1 (2 prompts / 48 PNGs), Gate G2 (20 prompts / 60 groups / 480 PNGs), offline winner locking (`select`), all 7 evaluators including isolated `HPSv3` (`evaluate`), and full statistical report (`report`). Zero failures, zero pending evaluators.

## 1. Pinned Upstream & Hardware

- **Upstream FMRG repository**: `https://github.com/jrrhuang/fmrg.git` @ `be485ba40f1d1c163b95ad61112aca6baa13ed22` (clean checkout).
- **Backbone & LoRA**:
  - `black-forest-labs/FLUX.1-dev` @ `45d95c497444bbaebe766e1528792fc9158c0c3a` (`bfloat16`, frozen).
  - `gabeguofanclub/flux-1-dev-flowmap-lsd` (`01-12-26/.../checkpoint-43000/pytorch_lora_weights.safetensors`, revision `cb28310c38f6cf595973f7a09b13927978e35a1e`, SHA256 `843627e2824e152efc7f3656667d061fb2ab7b9697233203ec1db456353564f8`).
- **Dataset**: Pick-a-Pic v2 `train` split exported via parquet column projection (`Min-Jaewon/pickapic-v2` @ `1c27174d0f`, 670 rows exported without downloading images -> 20 unique normalized prompts locked in `runs/fmrg20_m0_m7_m10/manifest.jsonl`).
- **GPU Server**: Vast.ai `NVIDIA A100-SXM4-40GB` (40 GB VRAM, 83 GiB system RAM, CUDA driver `595.91.07`).

## 2. Gate Verification Summary

| Gate | Scope | Status | Key Verification Results |
|---|---|---|---|
| **G0 (CPU & CUDA)** | Unit tests, NumPy oracle, dry-run | **PASS** | `flowmap_checks.py` PASS; `pytest -q` **22 passed**; CUDA `dry-run` `max_gR_diff=7.45e-8`, `max_gD_diff=5.12e-9` |
| **G1 (2 prompts)** | 6 groups, 48 PNGs (`512x512`) | **PASS** | `validate --limit 2`: `passed=true`, `0` errors/warnings; M7 step-0 `L=0.0`, steps 1–2 active; M10 `L`: `0.283 -> 0.142 -> 0.076`, `nfe_dino=0`; `replay_diff=0.0`; ImageReward tensor vs PIL `max_abs_diff=0.0281`, `order_inverted=false`; peak VRAM `33.47 GB`; visual sheet inspected |
| **G2 (20 prompts)** | 60 groups, 480 PNGs, 60 winners, 1,680 pairs, 480 LOO, 20 sheets | **PASS** | `validate --limit 20`: `passed=true`, `60/60` groups, `480/480` PNGs, `60` locked winners (`winner_set_sha256=c20fce69...`), `1,680` pairs, `480` LOO rows, `20` sheets, `pending_evaluators=[]`, `n_failures=0` |

## 3. Engineering Bugs Caught & Resolved

1. **Non-reentrant activation checkpointing + forward hook (`CheckpointError`)**:
   - Running pooling/L2-norm inside `JointBlock12ImageAttnHook._hook_fn` saved 5 extra autograd tensors during forward inside checkpointed block 12 vs backward recomputation after hook removal.
   - *Fix*: Store only raw `output[0]` reference in `_hook_fn` (zero ops inside checkpointed block) and compute FP32 token mean + L2-norm outside in `get_feature()`. Exact `0.0` gradient diff vs uncheckpointed forward.
2. **Isolated `HPSv3` environment & API argument order**:
   - `/dev/shm` on Vast.ai is mounted `noexec` (blocking `.so` mapping), and `hpsv3==1.0.0` `HPSv3RewardInferencer.reward(self, image_paths, prompts)` expects keyword/positional `(image_paths, prompts)`.
   - *Fix*: Installed isolated `/venv/hpsv3` on executable `/` (`hpsv3==1.0.0`, `transformers==4.45.2`, `qwen-vl-utils==0.0.14`, matching `torchvision`) and called `inf.reward(image_paths=[p], prompts=[pr])` via `--hpsv3-python /venv/hpsv3/bin/python`. All 480 images scored in `116.5s`.
3. **Vectorized 10,000-draw Spearman bootstrap**:
   - Replaced Python loop over `scipy.stats.spearmanr` with vectorized `scipy.stats.rankdata(..., axis=1, method="average")` + rowwise Pearson (`max_diff = 1.1e-16`), cutting `pilot report` runtime from ~3.5 min to <3s.

## 4. Key Experimental Highlights (`runs/fmrg20_m0_m7_m10/reports/report.md`)

- **M0 reference median**: `rho = 0.8230` (true even-N median over 160 M0 final images).
- **Group-8 (all 8 seeds pre-selection)**:
  - `min_reward`: `M0 = 0.0789`, `M7 = 0.1101` (`Δ = +0.0312`, 95% CI `[-0.0179, +0.0949]`, `14W/6L`), **`M10 = 0.1328` (`Δ = +0.0540`, 95% CI `[-0.0067, +0.1295]`, `15W/5L`)**.
  - `mean_reward`: `M0 = 0.7542`, `M7 = 0.7636` (`Δ = +0.0094`, `11W/9L`), **`M10 = 0.7693` (`Δ = +0.0152`, 95% CI `[+0.0021, +0.0312]`, `15W/5L`)**.
  - `dreamsim_mean`: `M0 = 0.2736`, `M7 = 0.2721` (**99.4% of M0**), **`M10 = 0.2729` (99.7% of M0)**; `duplicate_hash_rate = 0.0000` for all methods. Both M10 and M7 pass the `>= 95% M0 DreamSim` + higher `min_reward` gate.
- **Top-1 Winner vs Bo8 (`Top1.csv`, locked by ImageReward before held-out)**:
  - `ImageReward Top-1`: `M0 = 1.3028`, `M7 = 1.3049` (`+0.0021`, `13W/7L`), `M10 = 1.3117` (`+0.0089`, `11W/9L`).
  - `CLIP cosine Top-1`: `M0 = 0.2619`, `M7 = 0.2681` (`+0.0061`, `12W/8L`), `M10 = 0.2672` (`+0.0053`, `13W/7L`).
  - `HPSv3 Top-1` & `PickScore Top-1`: indistinguishable from M0 Bo8 (`M10 - M0`: HPSv3 `-0.0168` `10W/10L`, PickScore `-0.0120` `11W/9L`; `M7 - M0`: HPSv3 `-0.0716` `10W/10L`, PickScore `-0.0455` `7W/13L`).
- **Sampling Cost on A100-SXM4-40GB (`costs.csv`, excluding offline evaluators)**:
  - `M0_pure_Bo8` (20 groups): `183.35s`, peak VRAM `26,867.8 MB`, `800` transformer NFEs.
  - `M0_extra_ref_cache`: `0.60s` (`160` DINO NFEs).
  - `M7_guided_with_cache`: `686.13s`, peak VRAM `33,479.9 MB`, `1,280` transformer NFEs, `888` VJPs.
  - `M10_guided_with_cache`: `697.74s`, peak VRAM `33,479.9 MB`, `1,280` transformer NFEs, `960` VJPs.
  - `full_campaign_M0_once` (60 groups, 480 PNGs): **`1,559.71s` (`0.433` GPU-hours)** + `36.04s` model load + `0.35s` warmup.

## 5. Follow-up Run: `fmrg20_m0_m10_norm` (`grad_norm_mode: normalize`, `M10` vs `M0`)

- **Config**: `configs/pilot_m10_norm.yaml` (`methods: [M0, M10]`, `grad_norm_mode: normalize`, `step_size: 1.0`, `beta: 0.3`, reusing exact 20-prompt `manifest.jsonl` and verified `M0` cache/images).
- **Hardware**: Vast.ai `NVIDIA A100-PCIE-40GB` (`driver=595.112.07`), `validate --limit 20`: `passed=true`, `40/40` groups, `320/320` PNGs, `pending_evaluators=[]`, `n_failures=0`.
- **Breakthrough Results (`runs/fmrg20_m0_m10_norm/reports/report.md`)**:
  - **Top-1 Winner vs `M0 Bo8`**:
    - `ImageReward Top-1`: **`1.5960` vs `1.3028`** (`Δ = +0.2932`, 95% CI **`[+0.1792, +0.4506]`**, **`20/0/0` wins — 100% win rate across all 20 prompts**).
    - Held-out Top-1: `CLIP cosine` `+0.0100` (`12W/8L`); `PickScore` median Δ `+0.0145` (`11W/9L`, mean `-0.0315`); `HPSv3` median Δ `+0.0937` (`11W/9L`, mean `-0.0311`) — no held-out collapse.
  - **Group-8 Set Quality & Diversity (all 8 seeds pre-selection)**:
    - `mean_reward`: **`1.2086` vs `0.7542`** (`Δ = +0.4544`, 95% CI **`[+0.3421, +0.5673]`**, **`20/0/0` wins** — group mean beats `M0` `Best-of-4` `1.1940`).
    - `min_reward` (worst-of-8): **`0.5529` vs `0.0789`** (`Δ = +0.4740`, median Δ `+0.6449`, 95% CI **`[+0.1775, +0.7438]`**, **`16W/4L`**).
    - `SAT` (`r >= 0.8230`): **`80.0%` vs `50.0%`** (`Δ = +30.0%`, 95% CI `[+20.6%, +39.4%]`, **`16W/4T/0L`**).
    - `AllSAT` (all 8 seeds `>= 0.8230`): **`45.0%` vs `10.0%`** (`Δ = +35.0%`, 95% CI `[+15.0%, +55.0%]`, **`7W/13T/0L`**).
    - `DreamSim`: **`0.2889` vs `0.2736`** (**`105.6%` of `M0`**); closest-pair `dreamsim_min_pair` **`+0.0189`** (CI `[+0.0068, +0.0316]`, `15W/5L`); `dreamsim_nn_mean` **`+0.0157`** (CI `[+0.0042, +0.0283]`, `13W/7L`); `LPIPS` `0.6805` (`101.4%` M0); `DINO dist` `0.3631` (`101.2%` M0); `duplicate_hash_rate = 0.0000`.
  - **M10_norm GPU Sampling Time**: `652.39s` across 20 prompts (~`32.6s/prompt` with `M0` cache), peak VRAM `33,456.5 MB`.
