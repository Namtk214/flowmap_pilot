# Flow Map • Pilot 20-Prompt Bo8 (`M0`, `M7`, `M10`)

Reproducible CLI repository for the 20-prompt, $K=8$, $512^2$ FLUX.1-dev Flow Map LoRA pilot comparing:
- **`M0`**: Unguided Flow Map trajectory (same transitions & terminal jump as guided, correction disabled) with offline Bo8 selection. Caches detached `H0[j]` and `D0_final`.
- **`M7` (HH)**: Covariance Bures diversity loss on joint block 12 image-attention hidden features vs `M0` hidden features at the same step (`H0[j]`).
- **`M10` (HD)**: Gram Bures diversity loss on joint block 12 hidden features vs `M0` final DINOv2-L/14 CLS features (`D0_final`), trace-scaled by $\sqrt{\operatorname{tr}(G_{H_0(t)}) / (\operatorname{tr}(G_{D_{\mathrm{ref}}}) + \varepsilon)}$ after normalization.

Single guidance reward: `ImageReward-v1.0` raw standardized score (`step_size=1.0`, `beta=0.3`, `grad_norm_mode=none`, `num_steps=16`, `early_stop=4`, `unguided_steps=2`, `sample_mode=flow_map1`, `microbatch=1`).

## Repository Layout

- `configs/pilot.yaml` — Locked pilot configuration.
- `fmrg.commit` — Pinned upstream FMRG commit (`be485ba40f1d1c163b95ad61112aca6baa13ed22`).
- `scripts/export_pickapic.py` — Exports Pick-a-Pic v2 `train` captions to JSONL via parquet column projection (no image download when possible).
- `pilot/` — Core package:
  - `config.py`, `storage.py`, `manifest.py`, `cli.py`, `validate.py`
  - `flux.py`, `hooks.py`, `cache.py`
  - `reward.py`, `losses.py`, `guided.py`
  - `metrics.py`, `evaluate.py`, `report.py`
- `tests/` — Gate G0 CPU test suite + Appendix oracle (`tests/flowmap_checks.py`).
- `environment.lock` — Pinned upstream commit and environment lock metadata.
- `RUN_LOG.md` — Execution log recording completed CPU checks and pending GPU runs.

## Local CPU Verification (No GPU Required)

```bash
python -m pip install --no-build-isolation --no-deps -e .
python tests/flowmap_checks.py
python -m pytest -q
export CFG=configs/pilot.yaml
python -m pilot preflight --config "$CFG"
python -m pilot dry-run --config "$CFG" --device cpu
```

`dry-run` executes entirely in an isolated temporary directory using nonlinear CPU mocks and never writes into `runs/fmrg20_m0_m7_m10/`.

## GPU Server Reproduction Procedure

### 1. Upstream FMRG Checkout & Environment

```bash
mkdir -p vendor
git clone https://github.com/jrrhuang/fmrg.git vendor/fmrg
git -C vendor/fmrg checkout "$(cat fmrg.commit)"
cd vendor/fmrg
bash install.sh
conda activate fmrg_env
cd ../..

# Install pilot dependencies missing from fmrg_env (without downgrading core stack)
python -m pip install dreamsim pyarrow pytest
python -m pip install --no-deps -e .
```

### 2. HuggingFace Login & LoRA 512 Checkpoint

Accept the `black-forest-labs/FLUX.1-dev` and `yuvalkirstain/pickapic_v2` terms on HuggingFace, then authenticate (never commit tokens or weights):

```bash
huggingface-cli login
# Download only the 512 FlowMap LoRA (or run vendor/fmrg/checkpoints_download.sh)
mkdir -p vendor/fmrg/checkpoints/flux-flowmap-lora-512
huggingface-cli download gabeguofanclub/flux-1-dev-flowmap-lsd \
  01-12-26/runs/res_512_steps_50k_rank_64_lr_1e-4/checkpoint-43000/pytorch_lora_weights.safetensors \
  --local-dir vendor/fmrg/checkpoints/flux-flowmap-lora-512
mv vendor/fmrg/checkpoints/flux-flowmap-lora-512/01-12-26/runs/res_512_steps_50k_rank_64_lr_1e-4/checkpoint-43000/pytorch_lora_weights.safetensors \
   vendor/fmrg/checkpoints/flux-flowmap-lora-512/pytorch_lora_weights.safetensors
```

### 3. Preflight, Dataset Export, and Manifest Lock

```bash
export CFG=configs/pilot.yaml
python -m pilot preflight --config "$CFG" --check-hub --strict
python scripts/export_pickapic.py --output data/pickapic_train.jsonl --split train
python -m pilot manifest --config "$CFG" --input data/pickapic_train.jsonl
```

If an earlier dev manifest exists, pass `--existing-manifest /path/to/old_manifest.jsonl` to preserve its prefix order, prompt IDs, and seeds.

### 4. Gate G1 (First 2 Prompts — 48 PNGs)

```bash
python -m pilot run --config "$CFG" --limit 2 --resume
python -m pilot validate --config "$CFG" --limit 2
```

Inspect `validate` output (M7 step-0 loss ≈ 0, active diversity steps, M10 trace scaling & `nfe_dino == 0`, zero NaNs, projected remaining GPU-hours) and visually inspect a contact sheet before launching the remaining 18 prompts. Do **not** tune hyperparameters on the 2 prompts.

### 5. Gate G2 (Full 20 Prompts — 480 PNGs) & Offline Evaluation

```bash
python -m pilot run --config "$CFG" --limit 20 --resume
python -m pilot validate --config "$CFG" --limit 20
python -m pilot select --config "$CFG"
python -m pilot evaluate --config "$CFG" --resume
python -m pilot report --config "$CFG"
```

If `hpsv3` requires a separate environment due to dependency conflicts:
```bash
# Option A: run PickScore/CLIP/DreamSim/LPIPS/DINO first and mark HPSv3 pending
python -m pilot evaluate --config "$CFG" --resume --skip-hpsv3

# Option B: call an isolated HPSv3 Python interpreter directly
python -m pilot evaluate --config "$CFG" --resume --hpsv3-python /path/to/hpsv3_env/bin/python
```

All outputs are written atomically under `runs/fmrg20_m0_m7_m10/`.
