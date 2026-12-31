# Beyond DDIM: Autonomously Discovered Multi-Feature Update Rules

> **Full-Space 65,536-Dim Extension (`pCwOrM/eddim` Fork of [`kayuksel/eddim`](https://github.com/kayuksel/eddim)):**  
> This fork preserves the entire upstream `kayuksel/eddim` codebase untouched and adds a **zero-PCA, full-space 65,536-dim (`16 x 64 x 64`) Band-Split Trajectory Steering & Constant-Storage (`24-Byte`) WERR/FNS+OED** extension addressing the Table 1 PCA-256 FID bottleneck.
>
> **Sealed Zero-Leakage Results on `FLUX.1-schnell` (`512x512`, `NF4-FP16`, exact 64 blind `evaluate.py` prompts, `seed=777`):**
> - **2-Step (`50%` fewer steps):** **Constant-Storage `24-Byte` WERR/FNS v2** (`72 B` TMR, `0` learned matrices) beats DDIM across all 5 metrics (`FID 59.09` vs `59.28`, `LPIPS 0.2155` vs `0.2167` `p < 0.001`, `PSNR +0.076 dB`, `SSIM +0.0013`, `FullEV 0.8970` vs `0.8965`). **Track 2 Hybrid FNS+OED Band-Split (`19.7 KB`)** achieves the best 2-step LPIPS (`0.2126`, `-0.0041`, `p < 0.001`, `PSNR +0.181 dB`).
> - **3-Step (`25%` fewer steps):** **Track 1 Band-Split Trajectory Steering (`30.8 KB`, `3.55 ms/img`)** beats DDIM across all 5 metrics (`FID 38.02` vs `38.13`, `LPIPS 0.1300` vs `0.1377` `-5.6%` `p < 0.001`, `PSNR 23.025 dB` `+0.568 dB`, `SSIM 0.8125` `+0.0142`, `FullEV 0.9404` vs `0.9329`).
> - **Reports & Figures:** [English Technical Report](results/FULLSPACE_WERR_EDDIM_REPORT.md) | [Turkish Plain-Language Summary](results/FULLSPACE_WERR_EDDIM_SUMMARY_TR.md) | [300 DPI Metrics Figure](results/fullspace_benchmark/fig1_eddim_fullspace_breakthrough.png) | [300 DPI Visual Grid](results/fullspace_benchmark/fig2_flux_visual_comparison_annotated.png)
> - **Extension Contributors:** Volkan Dagli (`Anadolu University`, `ITouch Systems (Cukurova University Technopark)`), Daghan Dagli (`Toros University`).

![FLUX.1-schnell Full-Space 65,536-Dim Breakthrough](results/fullspace_benchmark/fig1_eddim_fullspace_breakthrough.png)

### Quick Reproduction (Full-Space Extension)

```bash
python tests/test_fullspace_samplers.py                  # Unit tests (TMR 576/576, Q16.16 parity, AB2, curved flow)
python scripts/run_flux_fullspace_benchmark.py           # Pass 1: 15-contender zero-leakage FLUX.1-schnell run
python scripts/run_flux_v2_freqsep_breakthrough.py       # Pass 2: Band-Split OED + Trajectory Steering + 24B v2
python results/generate_fullspace_figures.py             # Regenerate 300 DPI figures
```

---

## Upstream `kayuksel/eddim` Documentation

This repository contains the code, pretrained weights, and paper for reproducing
the experiments in:

> **Beyond DDIM: Autonomously Discovered Multi-Feature Update Rules Transfer
> Across Diffusion Architectures**

The discovered module replaces DDIM's single linear formula with 7 complementary
nonlinear features—bilinear cross-terms, gated projections, and intermediate
denoiser feature cross-terms—achieving **0.86 EV vs. 0.75 for DDIM** on Flux.1
Schnell (a +14.7% relative improvement), and enabling **2-step generation that
matches 4-step DDIM quality** (50% cost reduction).

## Repository Structure

```
evolved-sampler/
├── checkpoints/
│   ├── best_strategy_step.py              # Discovered BestStrategy module
│   └── best_strategy_step_globals.pt      # Pretrained projection weights (~520K params)
├── scripts/
│   ├── cache_trajectories.py              # Cache Flux trajectories + PCA (Step 1)
│   └── evaluate.py                        # Generate images + compute FID (Step 2)
├── examples/
│   └── quick_start.py                     # Minimal single-image generation
├── paper/
│   ├── main.tex                           # NeurIPS 2026 submission
│   ├── references.bib
│   ├── checklist.tex
│   └── neurips_2026.sty
├── requirements.txt
└── README.md
```

## Quick Start

### Prerequisites

```bash
pip install -r requirements.txt
```

You need a GPU with at least 24 GB VRAM to run Flux.1 Schnell in bfloat16.

### Step 1: Cache Flux Trajectories

Generate trajectory data from Flux.1 Schnell and compute PCA projections. This
only needs to be done once. Multi-GPU sharding is supported:

```bash
# Single GPU
python scripts/cache_trajectories.py \
    --outdir ./cached_trajectories \
    --n_images 500 --device cuda:0

# Multi-GPU (4 shards in parallel)
for i in 0 1 2 3; do
    python scripts/cache_trajectories.py \
        --outdir ./cached_trajectories \
        --n_images 500 --n_shards 4 --shard_id $i --device cuda:$i &
done
wait

# Merge shards and run PCA
python scripts/cache_trajectories.py \
    --outdir ./cached_trajectories --merge_shards
```

### Step 2: Generate a Single Image (2-step)

```bash
python examples/quick_start.py \
    --cache_dir ./cached_trajectories \
    --prompt "A majestic snow leopard resting on a rocky mountain ledge" \
    --n_steps 2 --output output.png
```

This generates a 512x512 image in only **2 denoising steps** (vs. 4 standard),
using the discovered velocity correction.

### Step 3: Reproduce Paper Results (FID Evaluation)

```bash
python scripts/evaluate.py \
    --cache_dir ./cached_trajectories \
    --checkpoint_dir ./checkpoints \
    --output_dir ./eval_results \
    --n_images 64 --height 512 --width 512
```

This generates images at 2-step and 3-step for both DDIM and the evolved method,
computes FID against the 4-step reference, and saves results to
`eval_results/results.json`.

**Expected results** (from the paper, Table 1):

| Method         | Steps | FID (vs. 4-step ref) |
|----------------|-------|---------------------|
| DDIM           | 2     | 63.1                |
| DDIM           | 3     | 41.6                |
| Evolved (ours) | 2     | 69.2                |
| Evolved (ours) | 3     | 49.7                |

## How It Works

### The Multi-Feature Module

Instead of DDIM's single formula `x0 = (z_t - sqrt(1-alpha_bar) * eps) / sqrt(alpha_bar)`,
the module computes 8 features:

1. **Flow-matching baseline**: `x0 = z_t - t * v_pred`
2. **Gated baseline**: `x0 * sigmoid(MLP(z_t))`
3. **Bilinear (gated)**: `(z_t @ W) * dim_gate`
4. **Cross-term (gated)**: `(v_pred @ W) * dim_gate`
5. **Time-gated bilinear**: `(z_t @ W) * sigmoid(t * w + b)`
6. **Norm-gated bilinear**: `(z_t @ W) * sigmoid(||z_t|| * w + b)`
7. **Early-mid cross**: `(dit_early @ W_e) * (dit_mid @ W_m) @ W_c`
8. **GELU bilinear**: `gelu(z_t @ W) * dim_gate`

These are combined via Ridge regression (fitted on cached trajectories) to
predict `x0` more accurately, then converted to a velocity correction that
replaces the model's output at each denoising step.

### Key Insight

The Hadamard product `(z_t @ W) * (eps @ W)` captures **second-order
interactions** between the noisy latent and the noise prediction that DDIM's
linear formula fundamentally cannot represent. This mathematical structure is
**universal** across denoiser architectures—weights discovered on a 36M U-Net
transfer zero-shot to a 12B DiT.

## License

MIT License. See [LICENSE](LICENSE).
