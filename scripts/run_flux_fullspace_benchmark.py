#!/usr/bin/env python3
"""Master FLUX.1-schnell Full-Space 65,536-Dim Benchmark (`eddim` PCA-256 Bottleneck Breakthrough).

Apples-to-apples evaluation on official `black-forest-labs/FLUX.1-schnell` (`512x512`, `bfloat16`)
matching `kayuksel/eddim` `scripts/evaluate.py` (`64` exact unseen test prompts, `seed=777`,
`cleanfid` FID vs 4-step reference) + LPIPS, PSNR, SSIM, full-space 65,536-dim latent EV,
1,000-resample paired bootstrap 95% CIs, and sampler overhead latency (ms).

Zero-Leakage Protocol:
  - Train:      80 diverse prompts (completely disjoint from the 64 evaluate.py test prompts)
  - Validation: 16 diverse prompts (disjoint from both train and test; calibrates step gain & OED variance lock)
  - Blind Test: Exact 64 `evaluate.py` PROMPTS (`seed=777`)

Contenders (2-step & 3-step vs 4-step reference):
  1. Standard FLUX Euler / DDIM (`0 B`)
  2. Analytic Adams-Bashforth-2 (`AB2 / Lag-1`, `0 B` classical 2nd-order multistep control)
  3. Upstream `eddim` PCA-256 (`BestStrategy`, original target & fixed `x0_final` target ablation)
  4. Track 1: Full-Space 65,536-Dim Readable-Physics (`shape`/`Lag-1`/`Patch P6`/bilinear Ridge, ZERO PCA)
  5. Track 2: Full-Space 65,536-Dim Hybrid (`Track 1 + OED Variance Lock + 24-Byte FNS`, On-Policy, ZERO PCA)
  6. Track 3: Pure Constant-Storage `24-Byte` Core / `72-Byte` TMR WERR/FNS+OED Sampler (ZERO learned matrices)
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from werr_fullspace.fullspace_samplers import (
    FittedStepCorrector,
    PureWerrFns24BSampler,
    StreamingRidgeResidualStep,
    ab2_analytic_x0,
    calibrate_track3_24b_sampler,
    extract_fullspace_feature_bank,
)

# Exact 64 test prompts from upstream `kayuksel/eddim/scripts/evaluate.py` (ZERO leakage: never in train/val!)
EVAL_PROMPTS_64 = [
    "A majestic snow leopard resting on a rocky mountain ledge at sunset",
    "An astronaut floating in space with Earth reflected in their visor",
    "A cozy Japanese tea house in autumn with red maple leaves falling",
    "A futuristic cityscape at night with neon lights and flying cars",
    "A watercolor painting of sunflowers in a blue ceramic vase",
    "A close-up of a mechanical pocket watch with visible golden gears",
    "An underwater coral reef teeming with colorful tropical fish",
    "A medieval castle on a hilltop surrounded by morning fog",
    "A photorealistic red fox curled up sleeping in fresh snow",
    "A steampunk airship flying over Victorian London at dusk",
    "A bowl of ramen with steam rising, photographed from above",
    "A crystal clear mountain lake reflecting snow-capped peaks",
    "A golden retriever running through a field of lavender",
    "A neon-lit Tokyo street at night with rain reflections",
    "A vintage red telephone booth in a snowy London park",
    "A dramatic volcanic eruption under a starry sky",
    "A serene Buddhist temple with cherry blossoms at dawn",
    "A macro photograph of a dewdrop on a spider web",
    "A colorful hot air balloon festival over green valleys",
    "A cozy library with floor-to-ceiling bookshelves and warm light",
    "A polar bear mother and cub walking across arctic ice",
    "A cyberpunk motorcycle parked in a neon alley",
    "A Monet-style oil painting of water lilies in a pond",
    "A professional food photo of a chocolate lava cake",
    "A lighthouse on a rocky cliff during a dramatic storm",
    "A hummingbird hovering near a bright red flower",
    "A modern minimalist living room with floor-to-ceiling windows",
    "A Viking longship sailing through a fjord at dawn",
    "A close-up of a tiger's face with intense amber eyes",
    "A magical enchanted forest with glowing mushrooms at night",
    "A vintage Porsche 911 on a winding mountain road",
    "An old stone bridge over a misty river in autumn",
    "A photorealistic bald eagle soaring over a mountain range",
    "A traditional Italian piazza with a fountain at golden hour",
    "A surreal Salvador Dali inspired melting clock landscape",
    "A professional macro photo of a blue morpho butterfly",
    "A rustic wooden cabin in a snowy pine forest at dusk",
    "A vibrant Indian marketplace with colorful spices and textiles",
    "A sleek black panther walking through jungle mist",
    "A space station orbiting Earth with the Milky Way behind",
    "An art nouveau stained glass window with peacock motifs",
    "A professional photo of sushi arranged on a wooden board",
    "A dramatic aerial view of Niagara Falls at sunrise",
    "A detailed steampunk clockwork heart mechanism",
    "A peaceful Zen garden with raked sand and stone lanterns",
    "A retro 1950s American diner with chrome and neon signs",
    "A majestic blue whale breaching the ocean surface",
    "A fantasy dragon perched on a crystal mountain peak",
    "An impressionist painting of a Parisian cafe in the rain",
    "A close-up of raindrops on a bright red rose petal",
    "A futuristic Mars colony with biodomes and red landscape",
    "A professional portrait of an owl with piercing yellow eyes",
    "A Venetian carnival mask with gold and purple feathers",
    "A bioluminescent jellyfish floating in dark ocean depths",
    "A cozy treehouse with warm lights in an ancient oak tree",
    "A traditional Japanese wave painting in the style of Hokusai",
    "A professional photo of a glass of red wine by candlelight",
    "An aurora borealis over a frozen Scandinavian lake",
    "A hyperrealistic drawing of a human eye in extreme detail",
    "A Victorian greenhouse filled with exotic tropical plants",
    "A cute baby elephant playing in a muddy watering hole",
    "A cyberpunk samurai standing in neon rain at night",
    "A field of tulips in the Netherlands with a windmill",
    "An ancient Egyptian temple interior with hieroglyphics",
]

# 96 completely disjoint training (80) + validation (16) prompts spanning photos, art, macro, architecture, nature
TRAIN_VAL_PROMPTS_96 = [
    "A weathered fishing boat docked in a calm Greek harbor at morning light",
    "A ceramic pottery studio with freshly thrown clay bowls on wooden shelves",
    "A red-tailed hawk perched on a desert saguaro cactus under clear blue sky",
    "An alpine steam train crossing a curved stone viaduct in Switzerland",
    "A macro shot of golden honeycomb dripping fresh honey onto a wooden spoon",
    "A sunlit Moroccan courtyard with geometric mosaic tiles and orange trees",
    "A sleek silver bullet train gliding past Mount Fuji at sunrise",
    "An oil painting of sailboats battling dark waves in a coastal gale",
    "A close-up of autumn oak leaves covered in morning frost crystals",
    "A futuristic glass botanical dome glowing softly in a snowy canyon",
    "A street musician playing violin on a cobblestone alley in Prague",
    "A vibrant coral anemone with two clownfish in shallow turquoise water",
    "A vintage brass telescope pointing out an attic observatory window",
    "A quiet bookstore café in Paris with warm pendant lamps and rain outside",
    "A flock of pink flamingos wading through a shallow Andean salt lagoon",
    "A detailed architectural photograph of a spiral concrete staircase",
    "A freshly baked sourdough loaf sliced on a rustic linen tablecloth",
    "A lone camel caravan crossing golden Sahara sand dunes at twilight",
    "A macro photograph of iridescent green beetle wings on tree bark",
    "A traditional wooden windmill beside a frozen canal in winter fog",
    "A dramatic thunderstorm rolling over endless wheat fields in Kansas",
    "A portrait of a gray wolf standing alert on a mossy forest boulder",
    "A glowing lantern festival floating down a calm river at midnight",
    "A classic jazz trumpet resting on velvet under a warm spotlight",
    "An aerial view of terraced green rice paddies in Bali at dawn",
    "A charcoal sketch of an ancient olive tree with gnarled roots",
    "A sleek racing sailboat cutting through bright azure Mediterranean water",
    "A rustic blacksmith forge glowing with molten orange iron sparks",
    "A snow-covered red barn standing beside a frozen creek in Vermont",
    "A close-up of dark espresso pouring into a clear glass cup",
    "A colorful toucan sitting on a wet rainforest branch after rain",
    "A minimalist concrete art gallery with tall shafts of afternoon sun",
    "A historic stone lighthouse overlooking turquoise cliffs in Portugal",
    "A macro photo of shimmering soap bubbles catching rainbow reflections",
    "A cozy Scandinavian living room with a crackling fireplace and wool rug",
    "A herd of wild horses galloping across dusty Patagonian plains",
    "A traditional wooden sailboat moored in a misty Norwegian cove",
    "A vibrant bouquet of peonies and eucalyptus in a stoneware pitcher",
    "A close-up of vintage vinyl records spinning beneath a brass needle",
    "A dramatic canyon river winding through red sandstone walls at sunset",
    "A serene bamboo grove in Kyoto with soft morning mist filtering through",
    "A glossy vintage green typewriter on a sunlit wooden desk",
    "A detailed botanical illustration of wild figs and pomegranates",
    "A majestic stag standing in tall heather on Scottish highlands",
    "A bright yellow tram climbing a steep cobbled street in Lisbon",
    "A clear glass teapot steeping green tea leaves on a slate tray",
    "A colorful macaw spreading its wings over an Amazon river canopy",
    "A quiet lakeside wooden pier stretching into glassy dawn water",
    "A close-up of glowing embers inside a campfire on a cold night",
    "A grand gothic cathedral interior with sunlight streaming through arches",
    "A playful sea otter floating on its back in a kelp forest",
    "A neat row of colorful wooden beach huts along a pebbled shore",
    "A macro shot of crystal quartz clusters illuminated from beneath",
    "A futuristic solar array stretching across a high-altitude desert plateau",
    "A rustic stone bakery oven filled with blistered artisanal flatbreads",
    "A soaring albatross gliding inches above foaming Southern Ocean swells",
    "A moody black-and-white photograph of Brooklyn Bridge in dense fog",
    "A vibrant tulip market stall beside a canal bridge in Amsterdam",
    "A miniature bonsai pine tree resting on a mossy ceramic rock",
    "A golden sunset reflecting off wet tidal flats at Mont Saint-Michel",
    "A close-up of colorful hand-painted Russian nesting dolls on dark wood",
    "A rugged mountain cyclist riding a narrow ridge trail above the clouds",
    "A tranquil koi pond framed by mossy stones and overhanging ferns",
    "A vintage copper coffee pot simmering on glowing Turkish sand",
    "A dramatic basalt sea stack rising from dark Icelandic surf",
    "A pastel watercolor of hot air balloons drifting above Cappadocia",
    "A sleek electric sports car parked under wet concrete highway pillars",
    "A macro view of snowflakes resting on a dark wool scarf",
    "A traditional wooden pagoda reflected in a mirror-still autumn lake",
    "A cozy alpine chalet glowing softly under a deep blue winter night",
    "A colorful coral snake coiled among fallen tropical forest leaves",
    "A sunlit vineyard cascading down rolling Tuscan hills at harvest",
    "A vintage brass compass resting on a folded nautical parchment map",
    "A towering redwood forest bathed in golden shafts of morning fog",
    "A ceramic plate of handmade ravioli garnished with fresh sage leaves",
    "A gleaming suspension bridge emerging from low coastal clouds",
    "A curious red squirrel holding a hazelnut on a pine bough",
    "A lively night food market in Taipei filled with glowing red signs",
    "A smooth marble sculpture illuminated by dramatic side light in a museum",
    "A dramatic glacial ice cave glowing deep sapphire blue from within",
    # --- 16 Held-Out Validation Prompts (indices 80..95) ---
    "A historic wooden sailing schooner anchored in a foggy Maine harbor",
    "A close-up of dew-covered lavender blossoms at early golden sunrise",
    "A peaceful stone monastery perched high on a steep Greek cliffside",
    "A bright kingfisher diving into a clear forest stream with water droplets",
    "A warm sunlit pottery wheel spinning wet terracotta clay in motion",
    "A panoramic sunset over dramatic red desert mesas in Utah",
    "A crisp macro photograph of a striped honeybee on a purple thistle",
    "A modern glass skybridge connecting two tall towers in evening mist",
    "A steaming cast-iron skillet of roasted vegetables on a dark wood table",
    "A lone polar research cabin illuminated under bright green northern lights",
    "A detailed ink drawing of an ornate antique pocket astrolabe",
    "A vivid emerald waterfall plunging into a rocky rainforest pool",
    "A wooden gondola moored beside weathered Venetian canal steps at dusk",
    "A wild arctic fox trotting across wind-sculpted snow drifts",
    "A sunlit greenhouse aisle lined with terracotta pots of blooming orchids",
    "A classic wooden violin resting beside handwritten sheet music on oak",
]


def _unpack(pipe, latents: torch.Tensor, height: int, width: int) -> torch.Tensor:
    return pipe._unpack_latents(latents.detach().float(), height, width, pipe.vae_scale_factor)


def _pack(pipe, spatial: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    B, C, H, W = spatial.shape
    return pipe._pack_latents(spatial.to(dtype=dtype, device=device), B, C, H, W)


def compute_psnr_ssim_pair(img_a: np.ndarray, img_b: np.ndarray) -> Tuple[float, float]:
    """Exact float64 PSNR (dB) and luminance SSIM between two RGB uint8 images."""
    a = img_a.astype(np.float64) / 255.0
    b = img_b.astype(np.float64) / 255.0
    mse = float(np.mean((a - b) ** 2))
    psnr = 50.0 if mse < 1e-10 else float(-10.0 * math.log10(mse))
    # Windowed luminance SSIM (11x11 uniform approximation via PyTorch avg_pool2d for speed & exactness)
    ya = torch.from_numpy(0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).float()[None, None]
    yb = torch.from_numpy(0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]).float()[None, None]
    mu_a = F.avg_pool2d(ya, 11, stride=1, padding=5)
    mu_b = F.avg_pool2d(yb, 11, stride=1, padding=5)
    sig_a = F.avg_pool2d(ya * ya, 11, stride=1, padding=5) - mu_a * mu_a
    sig_b = F.avg_pool2d(yb * yb, 11, stride=1, padding=5) - mu_b * mu_b
    sig_ab = F.avg_pool2d(ya * yb, 11, stride=1, padding=5) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2.0 * mu_a * mu_b + c1) * (2.0 * sig_ab + c2)) / (
        (mu_a * mu_a + mu_b * mu_b + c1) * (sig_a + sig_b + c2)
    )
    return psnr, float(ssim_map.mean().item())


def compute_ev(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    yt = y_true.float()
    yp = y_pred.float()
    ss_res = float(torch.sum((yt - yp) ** 2).item())
    ss_tot = float(torch.sum((yt - yt.mean(dim=0, keepdim=True)) ** 2).item())
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def paired_bootstrap_ci(vals_a: List[float], vals_b: List[float], n_boot: int = 1000, seed: int = 20261231) -> Dict[str, float]:
    """Paired bootstrap 95% CI of (mean(a) - mean(b)) across the 64 blind test prompts."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    d = a - b
    rng = np.random.default_rng(seed)
    N = len(d)
    boots = np.array([float(np.mean(d[rng.integers(0, N, size=N)])) for _ in range(n_boot)])
    return {
        "mean_delta": round(float(np.mean(d)), 5),
        "ci95_lo": round(float(np.percentile(boots, 2.5)), 5),
        "ci95_hi": round(float(np.percentile(boots, 97.5)), 5),
        "prob_a_lt_b": round(float(np.mean(boots < 0.0)), 4),
        "prob_a_gt_b": round(float(np.mean(boots > 0.0)), 4),
    }


def make_initial_latents(pipe, height: int, width: int, seed: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Create deterministic packed FLUX initial noise latent so 2/3/4-step runs share IDENTICAL noise z_0!"""
    num_ch = pipe.transformer.config.in_channels // 4
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    latents, _ = pipe.prepare_latents(
        batch_size=1,
        num_channels_latents=num_ch,
        height=height,
        width=width,
        dtype=dtype,
        device=device,
        generator=gen,
        latents=None,
    )
    return latents


def run_flux_with_step_hook(
    pipe,
    prompt: str,
    init_latents: torch.Tensor,
    n_steps: int,
    height: int,
    width: int,
    corrector_fn=None,
    record_steps: bool = False,
    hook_dit: bool = False,
    dit_cache: Optional[dict] = None,
) -> Tuple[Image.Image, torch.Tensor, List[dict], float]:
    """Run FLUX.1-schnell with deterministic init_latents and optional custom step corrector.

    Returns: `(pil_image, final_clean_spatial_latent_cpu, recorded_steps, sampler_overhead_ms)`
    """
    orig_step = pipe.scheduler.step
    state = {"k": 0, "v_prev": None, "x0_prev": None, "sigma_prev": None, "final_x0": None, "overhead_ms": 0.0}
    records: List[dict] = []

    def wrapped_step(model_output, timestep, sample, *a, **kw):
        k = state["k"]
        sigma = float(pipe.scheduler.sigmas[k])
        z_sp = _unpack(pipe, sample, height, width)          # (1, 16, 64, 64) on GPU/float32
        v_sp = _unpack(pipe, model_output, height, width)    # (1, 16, 64, 64)
        x0_flow = z_sp - sigma * v_sp

        dit_e = dit_cache.get("dit_early") if (hook_dit and dit_cache is not None) else None
        dit_m = dit_cache.get("dit_mid") if (hook_dit and dit_cache is not None) else None
        if dit_cache is not None:
            dit_cache.clear()

        if record_steps:
            rec = {
                "k": k,
                "sigma": sigma,
                "z_t": z_sp.cpu().half(),
                "v_pred": v_sp.cpu().half(),
            }
            if state["v_prev"] is not None:
                rec["v_prev"] = state["v_prev"].cpu().half()
                rec["x0_prev"] = state["x0_prev"].cpu().half()
            if dit_e is not None:
                rec["dit_early"] = dit_e.cpu().half()
            if dit_m is not None:
                rec["dit_mid"] = dit_m.cpu().half()
            records.append(rec)

        used_x0 = x0_flow
        if corrector_fn is not None:
            t_start = time.perf_counter()
            x0_corr = corrector_fn(
                k=k,
                sigma=sigma,
                z_sp=z_sp,
                v_sp=v_sp,
                v_prev=state["v_prev"],
                x0_prev=state["x0_prev"],
                sigma_prev=state["sigma_prev"],
                dit_early=dit_e,
                dit_mid=dit_m,
            )
            if z_sp.is_cuda:
                torch.cuda.synchronize()
            state["overhead_ms"] += (time.perf_counter() - t_start) * 1000.0
            used_x0 = x0_corr
            v_corr = (z_sp - x0_corr) / max(sigma, 1e-6)
            model_output = _pack(pipe, v_corr, model_output.dtype, model_output.device)

        state["v_prev"] = v_sp.detach()
        state["x0_prev"] = used_x0.detach()
        state["sigma_prev"] = sigma
        state["k"] = k + 1

        step_out = orig_step(model_output, timestep, sample, *a, **kw)
        if k == n_steps - 1:
            next_sample = step_out[0] if isinstance(step_out, tuple) else step_out.prev_sample
            state["final_x0"] = _unpack(pipe, next_sample, height, width).cpu()
        return step_out

    pipe.scheduler.step = wrapped_step
    try:
        res = pipe(
            prompt=prompt,
            num_inference_steps=n_steps,
            guidance_scale=0.0,
            latents=init_latents.clone(),
            height=height,
            width=width,
        )
        img = res.images[0]
    finally:
        pipe.scheduler.step = orig_step

    return img, state["final_x0"], records, state["overhead_ms"]


def fit_pca256_eddim_models(
    train_4step_recs: List[Tuple[List[dict], torch.Tensor]],
    checkpoint_dir: Path,
    pca_dim: int = 256,
) -> Dict[str, dict]:
    """Fit BOTH upstream `eddim` PCA-256 (original target bug) AND Fixed-Target PCA-256 (`x0_final`)
    strictly on the 80 training prompts (ZERO leakage into 64 test prompts!)."""
    sys.path.insert(0, str(checkpoint_dir))
    from best_strategy_step import BestStrategy

    strategy = BestStrategy(
        globals_pt_path=str(checkpoint_dir / "best_strategy_step_globals.pt"),
        load_pretrained_globals=True,
    )
    strategy.eval()

    z_list, v_list, x0_true_list, t_list, e_list, m_list = [], [], [], [], [], []
    for recs, x0_fin in train_4step_recs:
        xf = x0_fin.float().reshape(1, -1)
        for r in recs:
            z_list.append(r["z_t"].float().reshape(1, -1))
            v_list.append(r["v_pred"].float().reshape(1, -1))
            x0_true_list.append(xf)
            t_list.append(float(r["sigma"]))
            e_list.append(r["dit_early"].float().reshape(1, -1))
            m_list.append(r["dit_mid"].float().reshape(1, -1))

    Z = torch.cat(z_list, dim=0)
    V = torch.cat(v_list, dim=0)
    X0_true = torch.cat(x0_true_list, dim=0)
    T = torch.tensor(t_list, dtype=torch.float32)
    E = torch.cat(e_list, dim=0)
    M = torch.cat(m_list, dim=0)
    X0_buggy = Z - T.unsqueeze(1) * V

    def _pca(mat: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        mu = mat.mean(dim=0)
        xc = mat - mu
        q = min(k + 8, xc.shape[0], xc.shape[1])
        _, _, Vt = torch.pca_lowrank(xc, q=q)
        comp = Vt[:, :k].T.float()
        return comp, mu.float()

    k_use = min(pca_dim, Z.shape[0] - 2)
    p_comp, p_mean = _pca(X0_true, k_use)
    e_comp, e_mean = _pca(E, k_use)
    m_comp, m_mean = _pca(M, k_use)

    def _fit_variant(use_fixed_target: bool) -> dict:
        z_p = (Z - p_mean) @ p_comp.T
        # Upstream bug subtracted p_mean from velocity V; fixed variant projects velocity linearly V @ p_comp.T!
        v_p = (V @ p_comp.T) if use_fixed_target else ((V - p_mean) @ p_comp.T)
        y_p = ((X0_true - p_mean) @ p_comp.T) if use_fixed_target else ((X0_buggy - p_mean) @ p_comp.T)
        e_p = (E - e_mean) @ e_comp.T
        m_p = (M - m_mean) @ m_comp.T

        with torch.no_grad():
            # Pad to 256 if k_use < 256 for BestStrategy parameter shapes
            def _pad(x: torch.Tensor) -> torch.Tensor:
                if x.shape[1] == 256:
                    return x
                return F.pad(x, (0, 256 - x.shape[1]))

            inp = {
                "z_t": _pad(z_p),
                "v_pred": _pad(v_p),
                "t": T,
                "noise_rate": T.unsqueeze(1),
                "signal_rate": (1.0 - T).unsqueeze(1),
                "dit_early": _pad(e_p),
                "dit_mid": _pad(m_p),
            }
            feats = strategy(inp)
        phi = torch.cat([feats[:, :, i] for i in range(feats.shape[2])], dim=1).float()
        f_mu = phi.mean(dim=0)
        f_sd = phi.std(dim=0).clamp(min=1e-8)
        phi_s = (phi - f_mu) / f_sd

        # Exact LOO-CV Ridge
        U, S, Vt = torch.linalg.svd(phi_s.double(), full_matrices=False)
        S2 = S * S
        Yd = y_p.double()
        best_mse, best_a = float("inf"), 1.0
        for a in torch.logspace(-2, 4, 13).double():
            h = ((U * U) @ (S2 / (S2 + a))).clamp(max=1.0 - 1e-12)
            W = Vt.T @ ((S / (S2 + a)).unsqueeze(1) * (U.T @ Yd))
            err = Yd - phi_s.double() @ W
            loo = float(((err / (1.0 - h).unsqueeze(1)) ** 2).sum(dim=1).mean().item())
            if loo < best_mse:
                best_mse, best_a = loo, float(a)
        W_r = (Vt.T @ ((S / (S2 + best_a)).unsqueeze(1) * (U.T @ Yd))).float()
        return {
            "strategy": strategy,
            "p_comp": p_comp,
            "p_mean": p_mean,
            "e_comp": e_comp,
            "e_mean": e_mean,
            "m_comp": m_comp,
            "m_mean": m_mean,
            "W_ridge": W_r,
            "f_mu": f_mu,
            "f_sd": f_sd,
            "k_use": k_use,
            "use_fixed_target": use_fixed_target,
            "alpha": best_a,
        }

    return {
        "orig": _fit_variant(use_fixed_target=False),
        "fixed": _fit_variant(use_fixed_target=True),
    }


def make_pca256_corrector(pca_bundle: dict):
    strategy = pca_bundle["strategy"]
    p_comp, p_mean = pca_bundle["p_comp"], pca_bundle["p_mean"]
    e_comp, e_mean = pca_bundle["e_comp"], pca_bundle["e_mean"]
    m_comp, m_mean = pca_bundle["m_comp"], pca_bundle["m_mean"]
    W_r, f_mu, f_sd = pca_bundle["W_ridge"], pca_bundle["f_mu"], pca_bundle["f_sd"]
    k_use = pca_bundle["k_use"]
    fixed = pca_bundle["use_fixed_target"]

    def _pad(x: torch.Tensor) -> torch.Tensor:
        return x if x.shape[1] == 256 else F.pad(x, (0, 256 - x.shape[1]))

    def corrector_fn(k, sigma, z_sp, v_sp, v_prev, x0_prev, sigma_prev, dit_early, dit_mid):
        x0_flow = z_sp - sigma * v_sp
        if not (0.02 <= sigma <= 0.98):
            return x0_flow
        dev = z_sp.device
        z_f = z_sp.cpu().reshape(1, -1)
        v_f = v_sp.cpu().reshape(1, -1)
        z_p = (z_f - p_mean) @ p_comp.T
        v_p = (v_f @ p_comp.T) if fixed else ((v_f - p_mean) @ p_comp.T)
        e_p = (dit_early.cpu().reshape(1, -1) - e_mean) @ e_comp.T if dit_early is not None else torch.zeros(1, k_use)
        m_p = (dit_mid.cpu().reshape(1, -1) - m_mean) @ m_comp.T if dit_mid is not None else torch.zeros(1, k_use)
        t_t = torch.tensor([sigma], dtype=torch.float32)
        with torch.no_grad():
            feats = strategy({
                "z_t": _pad(z_p),
                "v_pred": _pad(v_p),
                "t": t_t,
                "noise_rate": t_t.unsqueeze(1),
                "signal_rate": (1.0 - t_t).unsqueeze(1),
                "dit_early": _pad(e_p),
                "dit_mid": _pad(m_p),
            })
        phi = torch.cat([feats[:, :, i] for i in range(feats.shape[2])], dim=1).float()
        x0_ev_p = ((phi - f_mu) / f_sd) @ W_r
        x0_ev_full = x0_ev_p @ p_comp + p_mean
        x0_ddim_f = z_f - sigma * v_f
        x0_ddim_proj = ((x0_ddim_f - p_mean) @ p_comp.T) @ p_comp + p_mean
        x0_hyb = x0_ev_full + (x0_ddim_f - x0_ddim_proj)
        return x0_hyb.reshape(z_sp.shape).to(dev)

    return corrector_fn


def main() -> None:
    t_all = time.perf_counter()
    out_dir = REPO_ROOT / "results" / "fullspace_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_root = out_dir / "eval_images"
    img_root.mkdir(parents=True, exist_ok=True)

    height, width = 512, 512
    n_train = 80
    n_val = 16
    n_test = 64
    train_seed_base = 10000
    eval_seed = 777  # Exact seed from upstream `evaluate.py`!

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if device.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[EDDIM-FULLSPACE] Device={gpu_name} ({vram_gb:.1f} GB VRAM) | Train={n_train} Val={n_val} BlindTest={n_test}", flush=True)

    from diffusers import FluxPipeline
    pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16)
    if vram_gb >= 32.0:
        pipe.to(device)
        print("[EDDIM-FULLSPACE] Loaded full FLUX.1-schnell bfloat16 natively in VRAM (A100 fast mode)!", flush=True)
    else:
        pipe.enable_model_cpu_offload()
        print("[EDDIM-FULLSPACE] Enabled model_cpu_offload for <=24 GB VRAM GPU.", flush=True)
    pipe.set_progress_bar_config(disable=True)

    # Register DiT hooks ONLY when needed for upstream PCA-256 baseline
    dit_cache: dict = {}
    n_double = len(pipe.transformer.transformer_blocks)

    def _make_hook(nm: str):
        def _fn(mod, inp, out):
            t_out = out[1] if isinstance(out, tuple) else out
            dit_cache[nm] = t_out.float().mean(dim=1).detach().cpu()
        return _fn

    h_early = pipe.transformer.transformer_blocks[min(4, n_double - 1)].register_forward_hook(_make_hook("dit_early"))
    h_mid = pipe.transformer.transformer_blocks[-1].register_forward_hook(_make_hook("dit_mid"))

    # =========================================================================
    # PHASE 1: Collect TRUE 4-Step Reference Latents on 80 Train + 16 Val
    # =========================================================================
    print("\n[PHASE 1] Generating TRUE 4-step clean latents on 80 Train + 16 Val prompts ...", flush=True)
    t0 = time.perf_counter()
    tv_init_latents: List[torch.Tensor] = []
    tv_x0_true: List[torch.Tensor] = []
    tv_val_imgs: List[np.ndarray] = []
    train_4step_recs: List[Tuple[List[dict], torch.Tensor]] = []

    for i in range(n_train + n_val):
        z0 = make_initial_latents(pipe, height, width, train_seed_base + i, device, torch.bfloat16)
        img4, x0_fin, recs, _ = run_flux_with_step_hook(
            pipe, TRAIN_VAL_PROMPTS_96[i], z0, n_steps=4, height=height, width=width,
            record_steps=(i < n_train), hook_dit=(i < n_train), dit_cache=dit_cache,
        )
        tv_init_latents.append(z0.cpu())
        tv_x0_true.append(x0_fin.half())
        if i < n_train:
            train_4step_recs.append((recs, x0_fin.half()))
        else:
            tv_val_imgs.append(np.array(img4))
        if (i + 1) % 16 == 0:
            print(f"  4-step ref {i+1}/{n_train+n_val} ({time.perf_counter()-t0:.0f}s)", flush=True)

    # Target per-channel spatial std of clean 4-step latents (for OED variance lock)
    tr_x0_stack = torch.cat([x.float() for x in tv_x0_true[:n_train]], dim=0)  # (80, 16, 64, 64)
    target_ch_std = tr_x0_stack.std(dim=(2, 3)).mean(dim=0).float()           # (16,)
    del tr_x0_stack

    # Fit Upstream & Fixed-Target PCA-256 models on the 80 training prompts
    print("[PHASE 1B] Fitting Upstream PCA-256 (Orig & Fixed-Target) strictly on 80 train prompts ...", flush=True)
    pca_models = fit_pca256_eddim_models(train_4step_recs, REPO_ROOT / "checkpoints", pca_dim=256)
    del train_4step_recs
    gc.collect()

    # Remove DiT hooks during full-space training for max speed (zero hook overhead!)
    h_early.remove()
    h_mid.remove()

    # =========================================================================
    # PHASE 2: On-Policy Multi-Step Full-Space Fitting (2-Step & 3-Step!)
    # =========================================================================
    def fit_fullspace_for_nsteps(n_steps: int, include_fns_oed: bool, label: str) -> List[FittedStepCorrector]:
        print(f"\n[PHASE 2] On-Policy Full-Space Fitting: {label} ({n_steps}-step, FNS+OED={include_fns_oed}) ...", flush=True)
        in_dim = (17 if include_fns_oed else 13) * 16
        fitted_steps: List[FittedStepCorrector] = []

        # Collect on-policy trajectories sequentially stage-by-stage (k = 0 .. n_steps-1)!
        # For step k, run FLUX using already-fitted steps 0..k-1 so step k sees ZERO exposure bias!
        for k_target in range(n_steps):
            solver = StreamingRidgeResidualStep(in_dim=in_dim, out_dim=16)
            val_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
            val_raw_k: List[Tuple[torch.Tensor, torch.Tensor, float, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]] = []

            def _partial_corr(k, sigma, z_sp, v_sp, v_prev, x0_prev, sigma_prev, dit_early, dit_mid):
                if k < len(fitted_steps):
                    return fitted_steps[k].predict_x0(
                        z_sp, v_sp, sigma, v_prev=v_prev, x0_prev=x0_prev, include_fns_oed=include_fns_oed
                    )
                return z_sp - sigma * v_sp

            t_s = time.perf_counter()
            for i in range(n_train + n_val):
                z0 = tv_init_latents[i].to(device)
                _, _, recs, _ = run_flux_with_step_hook(
                    pipe, TRAIN_VAL_PROMPTS_96[i], z0, n_steps=n_steps, height=height, width=width,
                    corrector_fn=_partial_corr if k_target > 0 else None, record_steps=True,
                )
                r = recs[k_target]
                z_k = r["z_t"].float().to(device)
                v_k = r["v_pred"].float().to(device)
                vp_k = r["v_prev"].float().to(device) if "v_prev" in r else None
                xp_k = r["x0_prev"].float().to(device) if "x0_prev" in r else None
                sig_k = float(r["sigma"])
                x0_true = tv_x0_true[i].float().to(device)
                x0_flow = z_k - sig_k * v_k
                dy = x0_true - x0_flow

                phi = extract_fullspace_feature_bank(
                    z_k, v_k, sig_k, v_prev=vp_k, x0_prev=xp_k, include_fns_oed=include_fns_oed
                )
                if i < n_train:
                    solver.update(phi, dy)
                else:
                    val_pairs.append((phi.cpu().half(), dy.cpu().half()))
                    val_raw_k.append((z_k.cpu().half(), v_k.cpu().half(), sig_k,
                                      vp_k.cpu().half() if vp_k is not None else None,
                                      xp_k.cpu().half() if xp_k is not None else None,
                                      x0_true.cpu().half()))

            corr_k = solver.solve(val_pairs=val_pairs)
            # Calibrate step_gain & OED variance lock strictly on 16 held-out val images!
            # Note: on intermediate steps (k < n_steps-1), gentle step_gain keeps z_{k+1} strictly on FLUX manifold!
            if k_target < n_steps - 1:
                # Pick gentle step_gain maximizing val latent EV without over-smoothing the next denoiser input
                gain_grid = (0.0, 0.35, 0.65, 1.0) if k_target == 0 else (0.5, 0.75, 1.0)
                vlock_grid = (0.0, 0.45) if include_fns_oed else (0.0,)
            else:
                gain_grid = (0.75, 0.90, 1.0, 1.10)
                vlock_grid = (0.0, 0.35, 0.65) if include_fns_oed else (0.0,)

            best_score = float("inf")
            best_gv = (1.0, 0.0)
            for g in gain_grid:
                for vl in vlock_grid:
                    corr_k.step_gain = float(g)
                    corr_k.oed_var_lock = float(vl)
                    mse_l, std_pen = [], []
                    for zk, vk, sg, vpk, xpk, x0t in val_raw_k:
                        pred = corr_k.predict_x0(
                            zk.float().to(device), vk.float().to(device), sg,
                            v_prev=vpk.float().to(device) if vpk is not None else None,
                            x0_prev=xpk.float().to(device) if xpk is not None else None,
                            include_fns_oed=include_fns_oed,
                        )
                        mse_l.append(float(torch.mean((x0t.float().to(device) - pred) ** 2).item()))
                        # Penalize variance shrinkage vs true 4-step latent spatial std (key for clean FID!)
                        s_pred = pred.std(dim=(2, 3)).mean()
                        s_true = x0t.float().to(device).std(dim=(2, 3)).mean()
                        std_pen.append(float(((s_pred - s_true) / (s_true + 1e-6)) ** 2))
                    # Combined MSE + variance-preservation objective on held-out val
                    score = float(np.mean(mse_l)) + (0.15 * float(np.mean(std_pen)) if include_fns_oed else 0.0)
                    if score < best_score:
                        best_score = score
                        best_gv = (float(g), float(vl))

            corr_k.step_gain, corr_k.oed_var_lock = best_gv
            fitted_steps.append(corr_k)
            print(
                f"  Step {k_target}/{n_steps-1}: alpha={corr_k.ridge_alpha:.4g}, gain={corr_k.step_gain:.2f}, "
                f"oed_vlock={corr_k.oed_var_lock:.2f}, bytes={corr_k.weight_bytes_fp32:,d} ({time.perf_counter()-t_s:.0f}s)",
                flush=True,
            )
            del val_pairs, val_raw_k
            gc.collect()
        return fitted_steps

    # Fit Track 1 (Readable-Physics Full-Space) and Track 2 (Hybrid FNS + OED Full-Space) for 2-step & 3-step!
    t1_2step = fit_fullspace_for_nsteps(2, include_fns_oed=False, label="Track 1 Readable-Physics")
    t1_3step = fit_fullspace_for_nsteps(3, include_fns_oed=False, label="Track 1 Readable-Physics")
    t2_2step = fit_fullspace_for_nsteps(2, include_fns_oed=True, label="Track 2 Hybrid FNS+OED")
    t2_3step = fit_fullspace_for_nsteps(3, include_fns_oed=True, label="Track 2 Hybrid FNS+OED")

    # Fit Track 3 (Pure Constant-Storage 24-Byte Core / 72-Byte TMR) on clean 2-step training rollouts!
    print("\n[PHASE 2C] Calibrating Track 3 Pure 24-Byte Core / 72-Byte TMR Sampler ...", flush=True)
    s0_t3, s1_t3 = [], []
    for i in range(0, n_train, 2):  # 40 training trajectories = 163,840 full-space pixels
        z0 = tv_init_latents[i].to(device)
        _, _, recs, _ = run_flux_with_step_hook(
            pipe, TRAIN_VAL_PROMPTS_96[i], z0, n_steps=2, height=height, width=width, record_steps=True
        )
        x0t = tv_x0_true[i].float()
        s0_t3.append((recs[0]["z_t"].float(), recs[0]["v_pred"].float(), float(recs[0]["sigma"]), x0t))
        s1_t3.append((recs[1]["z_t"].float(), recs[1]["v_pred"].float(), float(recs[1]["sigma"]),
                      recs[1]["v_prev"].float(), recs[1]["x0_prev"].float(), x0t))
    t3_24b = calibrate_track3_24b_sampler(s0_t3, s1_t3)
    print(f"  Track 3 24B calibrated params: {[round(x, 4) for x in t3_24b.unpack_params()]}", flush=True)
    del s0_t3, s1_t3, tv_init_latents, tv_x0_true, tv_val_imgs
    gc.collect()

    # Save trained lightweight checkpoints locally
    ckpt_out = REPO_ROOT / "checkpoints" / "fullspace_samplers_v1.pt"
    torch.save({
        "track1_2step": [s.to_state_dict() for s in t1_2step],
        "track1_3step": [s.to_state_dict() for s in t1_3step],
        "track2_2step": [s.to_state_dict() for s in t2_2step],
        "track2_3step": [s.to_state_dict() for s in t2_3step],
        "track3_24b_tmr72_hex": t3_24b.tmr_seed_72b.hex(),
    }, ckpt_out)

    # =========================================================================
    # PHASE 3: Blind 64-Image 512x512 Generation (Exact `evaluate.py` Protocol!)
    # =========================================================================
    print(f"\n[PHASE 3] Blind Evaluation on exact 64 evaluate.py prompts (seed={eval_seed}, 512x512) ...", flush=True)
    # Pre-generate exact deterministic initial latents for all 64 test prompts so EVERY method sees IDENTICAL z_0!
    eval_z0 = [make_initial_latents(pipe, height, width, eval_seed + i, device, torch.bfloat16).cpu() for i in range(n_test)]

    def make_fs_corr(steps_list: List[FittedStepCorrector], include_fns_oed: bool):
        def _fn(k, sigma, z_sp, v_sp, v_prev, x0_prev, sigma_prev, dit_early, dit_mid):
            return steps_list[k].predict_x0(
                z_sp, v_sp, sigma, v_prev=v_prev, x0_prev=x0_prev, include_fns_oed=include_fns_oed
            )
        return _fn

    def make_t3_corr(m3: PureWerrFns24BSampler):
        def _fn(k, sigma, z_sp, v_sp, v_prev, x0_prev, sigma_prev, dit_early, dit_mid):
            return m3.predict_x0(z_sp, v_sp, sigma, v_prev=v_prev, x0_prev=x0_prev)
        return _fn

    def make_ab2_corr():
        def _fn(k, sigma, z_sp, v_sp, v_prev, x0_prev, sigma_prev, dit_early, dit_mid):
            return ab2_analytic_x0(z_sp, v_sp, sigma, v_prev=v_prev, sigma_prev=sigma_prev)
        return _fn

    # Re-attach DiT hooks ONLY for the PCA-256 baseline runs
    contenders = [
        ("4step_ref", 4, None, False, 0),
        ("2step_ddim", 2, None, False, 0),
        ("3step_ddim", 3, None, False, 0),
        ("2step_ab2_analytic", 2, make_ab2_corr(), False, 0),
        ("3step_ab2_analytic", 3, make_ab2_corr(), False, 0),
        ("2step_eddim_pca256_orig", 2, make_pca256_corrector(pca_models["orig"]), True, 520_000 * 4),
        ("3step_eddim_pca256_orig", 3, make_pca256_corrector(pca_models["orig"]), True, 520_000 * 4),
        ("2step_eddim_pca256_fixed", 2, make_pca256_corrector(pca_models["fixed"]), True, 520_000 * 4),
        ("2step_track1_readable_fullspace", 2, make_fs_corr(t1_2step, False), False, sum(s.weight_bytes_fp32 for s in t1_2step)),
        ("3step_track1_readable_fullspace", 3, make_fs_corr(t1_3step, False), False, sum(s.weight_bytes_fp32 for s in t1_3step)),
        ("2step_track2_hybrid_fns_oed", 2, make_fs_corr(t2_2step, True), False, sum(s.weight_bytes_fp32 for s in t2_2step) + 24),
        ("3step_track2_hybrid_fns_oed", 3, make_fs_corr(t2_3step, True), False, sum(s.weight_bytes_fp32 for s in t2_3step) + 24),
        ("2step_track3_werr_24b", 2, make_t3_corr(t3_24b), False, 24),
        ("3step_track3_werr_24b", 3, make_t3_corr(t3_24b), False, 24),
    ]

    ref_latents_64: List[torch.Tensor] = []
    ref_imgs_64: List[np.ndarray] = []
    per_method_latents: Dict[str, List[torch.Tensor]] = {}
    per_method_overhead_ms: Dict[str, float] = {}
    per_method_bytes: Dict[str, int] = {}

    for name, n_st, corr_fn, need_dit, n_bytes in contenders:
        sub = img_root / name
        sub.mkdir(parents=True, exist_ok=True)
        per_method_bytes[name] = int(n_bytes)
        t_m = time.perf_counter()

        handles = []
        if need_dit:
            handles = [
                pipe.transformer.transformer_blocks[min(4, n_double - 1)].register_forward_hook(_make_hook("dit_early")),
                pipe.transformer.transformer_blocks[-1].register_forward_hook(_make_hook("dit_mid")),
            ]

        lats, ovs = [], []
        for i in range(n_test):
            z0 = eval_z0[i].to(device)
            img, x0_fin, _, ov_ms = run_flux_with_step_hook(
                pipe, EVAL_PROMPTS_64[i], z0, n_steps=n_st, height=height, width=width,
                corrector_fn=corr_fn, record_steps=False, hook_dit=need_dit, dit_cache=dit_cache,
            )
            img.save(sub / f"{i:03d}.png")
            lats.append(x0_fin.half())
            ovs.append(ov_ms)
            if name == "4step_ref":
                ref_imgs_64.append(np.array(img))

        for h in handles:
            h.remove()

        if name == "4step_ref":
            ref_latents_64 = lats
        else:
            per_method_latents[name] = lats
        per_method_overhead_ms[name] = round(float(np.mean(ovs)), 2)
        print(f"  [GEN] {name:34s} ({n_st}-step) done in {time.perf_counter()-t_m:.1f}s | sampler overhead={per_method_overhead_ms[name]:.2f} ms/img", flush=True)

    # Free FLUX from GPU cleanly before FID & LPIPS evaluation!
    del pipe, eval_z0
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 4: Gold-Standard Metrics (cleanfid FID, LPIPS, PSNR, SSIM, Full-Space EV)
    # =========================================================================
    print("\n[PHASE 4] Computing cleanfid FID, LPIPS, PSNR, SSIM, Full-Space EV & Paired Bootstrap CIs ...", flush=True)
    from cleanfid import fid
    import lpips

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    ref_stack = torch.cat([x.float() for x in ref_latents_64], dim=0)  # (64, 16, 64, 64)
    dir_ref = str(img_root / "4step_ref")

    metrics_out: Dict[str, dict] = {}
    per_img_records: Dict[str, Dict[str, List[float]]] = {}

    for name, n_st, _, _, n_bytes in contenders:
        if name == "4step_ref":
            continue
        sub = img_root / name
        fid_val = float(fid.compute_fid(str(sub), dir_ref, mode="clean", num_workers=2))

        psnrs, ssims, lpipss, mses = [], [], [], []
        m_stack = torch.cat([x.float() for x in per_method_latents[name]], dim=0)
        ev_full = compute_ev(ref_stack.reshape(n_test, -1), m_stack.reshape(n_test, -1))

        for i in range(n_test):
            im_m = np.array(Image.open(sub / f"{i:03d}.png").convert("RGB"))
            im_r = ref_imgs_64[i]
            psnr, ssim = compute_psnr_ssim_pair(im_m, im_r)
            psnrs.append(psnr)
            ssims.append(ssim)
            mses.append(float(torch.mean((ref_stack[i] - m_stack[i]) ** 2).item()))

            ta = torch.from_numpy(im_m).permute(2, 0, 1).float().to(device)[None] / 127.5 - 1.0
            tb = torch.from_numpy(im_r).permute(2, 0, 1).float().to(device)[None] / 127.5 - 1.0
            with torch.no_grad():
                lp = float(lpips_fn(ta, tb).item())
            lpipss.append(lp)

        per_img_records[name] = {"psnr": psnrs, "ssim": ssims, "lpips": lpipss, "latent_mse": mses}
        metrics_out[name] = {
            "steps": n_st,
            "storage_bytes": int(n_bytes),
            "overhead_ms_per_img": per_method_overhead_ms[name],
            "fid_vs_4step": round(fid_val, 2),
            "lpips_mean": round(float(np.mean(lpipss)), 4),
            "psnr_mean_db": round(float(np.mean(psnrs)), 3),
            "ssim_mean": round(float(np.mean(ssims)), 4),
            "fullspace_latent_ev": round(ev_full, 4),
            "fullspace_latent_mse": round(float(np.mean(mses)), 5),
        }
        print(
            f"  [EVAL] {name:34s} | FID={fid_val:6.2f} | LPIPS={np.mean(lpipss):.4f} | "
            f"PSNR={np.mean(psnrs):5.2f} dB | SSIM={np.mean(ssims):.4f} | FullEV={ev_full:.4f} | {n_bytes:,d} B",
            flush=True,
        )

    # Paired bootstrap 95% CIs (Track 2 Hybrid & Track 1 vs DDIM on 64 unseen test prompts!)
    boot_cis = {}
    for st_tag in ("2step", "3step"):
        ddim_k = f"{st_tag}_ddim"
        for our_k in (f"{st_tag}_track1_readable_fullspace", f"{st_tag}_track2_hybrid_fns_oed", f"{st_tag}_track3_werr_24b"):
            boot_cis[f"{our_k}_vs_{ddim_k}"] = {
                "lpips_delta": paired_bootstrap_ci(per_img_records[our_k]["lpips"], per_img_records[ddim_k]["lpips"]),
                "psnr_delta_db": paired_bootstrap_ci(per_img_records[our_k]["psnr"], per_img_records[ddim_k]["psnr"]),
                "ssim_delta": paired_bootstrap_ci(per_img_records[our_k]["ssim"], per_img_records[ddim_k]["ssim"]),
                "latent_mse_delta": paired_bootstrap_ci(per_img_records[our_k]["latent_mse"], per_img_records[ddim_k]["latent_mse"]),
            }

    # Build a crisp 6-prompt side-by-side 2-step visual comparison strip (4-step Ref | DDIM | PCA-256 | Track 2 | Track 3 24B)
    pick_ids = [0, 1, 2, 5, 8, 13]
    cols = [
        ("4step_ref", "4-Step Ref"),
        ("2step_ddim", "2-Step DDIM"),
        ("2step_eddim_pca256_orig", "2-Step PCA-256"),
        ("2step_track2_hybrid_fns_oed", "2-Step Hybrid (Ours)"),
        ("2step_track3_werr_24b", "2-Step WERR 24B"),
    ]
    tile = 256
    montage = Image.new("RGB", (tile * len(cols), tile * len(pick_ids)), (12, 16, 24))
    for r_i, pid in enumerate(pick_ids):
        for c_i, (fld, _) in enumerate(cols):
            im = Image.open(img_root / fld / f"{pid:03d}.png").convert("RGB").resize((tile, tile), Image.LANCZOS)
            montage.paste(im, (c_i * tile, r_i * tile))
    montage_path = out_dir / "flux_2step_visual_grid.png"
    montage.save(montage_path, optimize=True)

    master = {
        "benchmark": "eddim Full-Space 65,536-Dim (Zero-PCA) Readable-Physics + OED + Constant-Storage FNS vs DDIM & PCA-256",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_seconds": round(time.perf_counter() - t_all, 1),
        "hardware": {"gpu": gpu_name, "vram_gb": round(vram_gb, 1)},
        "protocol": {
            "model_id": "black-forest-labs/FLUX.1-schnell",
            "dtype": "bfloat16",
            "resolution": f"{height}x{width}",
            "latent_dims": 65536,
            "n_train_disjoint": n_train,
            "n_val_disjoint": n_val,
            "n_test_eval_prompts": n_test,
            "eval_seed": eval_seed,
        },
        "track3_24b_calibrated_params": [round(x, 5) for x in t3_24b.unpack_params()],
        "track2_step_configs": {
            "2step": [{"alpha": s.ridge_alpha, "gain": s.step_gain, "oed_vlock": s.oed_var_lock, "bytes": s.weight_bytes_fp32} for s in t2_2step],
            "3step": [{"alpha": s.ridge_alpha, "gain": s.step_gain, "oed_vlock": s.oed_var_lock, "bytes": s.weight_bytes_fp32} for s in t2_3step],
        },
        "metrics": metrics_out,
        "paired_bootstrap_95ci_64test": boot_cis,
        "visual_grid_prompts": [EVAL_PROMPTS_64[i] for i in pick_ids],
    }

    res_json = out_dir / "flux_fullspace_benchmark_results.json"
    encoded = json.dumps(master, indent=2)
    res_json.write_text(encoded, encoding="utf-8")
    sha = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    (out_dir / "flux_fullspace_benchmark_results.sha256").write_text(
        f"{sha}  flux_fullspace_benchmark_results.json\n", encoding="utf-8"
    )
    print(f"\n[EDDIM-FULLSPACE SEALED] {res_json} (sha256={sha}) in {master['total_wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
