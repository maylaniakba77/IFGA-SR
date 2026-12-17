# FGA Integration & Training Guide

This document describes how the **FGA (Fourier-Guided Attention) upsampler** is integrated
into the frozen InvSR pipeline, how it is trained, and which configuration produced the
reported results ([`RESULTS.md`](RESULTS.md)). For running the pipeline on Modal, see
[`MODAL.md`](MODAL.md).

---

## 1. Overview

InvSR performs arbitrary-step image super-resolution via diffusion inversion. Its final stage
is a **VAE decoder** that maps the sampled latent back to pixel space. That decoder is a
generic SD-Turbo autoencoder — it was never trained for super-resolution, and its nearest/conv
upsamplers are a known source of high-frequency detail loss.

FGA addresses this by attaching a lightweight attention branch to the decoder's upsampling
stages and training it with a **frequency-domain loss**. Everything else in InvSR (VAE encoder,
noise predictor, SD-Turbo U-Net, and the original decoder weights) remains **completely
frozen**.

### Design principles

| Principle | Implementation |
|---|---|
| **Non-destructive** | FGA is a *residual* branch: `output = original_upsampler(x) + gain · fga(x)` |
| **Zero-init start** | `fga.unembed` weights/bias are zero-initialized, so at step 0 the model is **bit-identical to baseline InvSR** |
| **Minimal footprint** | Only FGA parameters are trainable (~0.3M for `partial`); checkpoints are 1–2 MB |
| **Cheap to train** | Backbone latents are pre-cached, so one training step is just `vae.decode(...)` |
| **Backward compatible** | Default `fga_mode` is `"none"`; existing configs behave exactly as before |
| **Inference-time control** | `gain` scales the residual without retraining (`0` = exact baseline) |

---

## 2. Component Map

```
fga/archs/                      (ported from the FGA-SR paper)
├── fga_arch.py       FGA module, CAL (Correlation Attention Layer), OWXRA attention
├── subpixmlp.py      SubPixelMLP — LR→HR feature expansion used inside FGA
└── arch_util.py      MLP, trunc_normal_, conv_flops helpers

fga_integration/
├── fga_upsampler.py  FGAUpsample2D — residual wrapper around a diffusers Upsample2D
├── patch_decoder.py  inject_fga() — swaps decoder upsamplers in-place
├── make_pairs.py     Stage 0: synthesises LR/GT pairs with InvSR's Real-ESRGAN degradation
├── cache_latents.py  Stage 1: runs frozen InvSR once, dumps latents + GT to disk
├── losses.py         FGALoss (pixel + frequency [+ LPIPS] [+ sharpness]), monitoring metrics
├── discriminator.py  PatchGAN + hinge losses (optional, unused in v2.1)
└── train_fga.py      Stage 2: fine-tunes FGA only

modal_train.py        Runs every stage on Modal GPUs (see MODAL.md)
```

Changes to original InvSR code are limited to `sampler_invsr.py` (+32 lines, loads the FGA
checkpoint) and `inference_invsr.py` (+20 lines, three CLI flags). See §7.

### Data flow

```
HR images (LSDIR + FFHQ)
   │  make_pairs.py — Real-ESRGAN degradation (InvSR's own classes)
   ▼
LR image
   │
   ▼  (FROZEN — run once, cached to disk by cache_latents.py)
VAE Encoder → Noise Predictor → SD-Turbo U-Net
   │
   ▼  latent (4, H/8, W/8)
VAE Decoder
   ├─ up_block[0].upsamplers[0]  ──┐
   ├─ up_block[1].upsamplers[0]    │  ← FGA injected here
   ├─ up_block[2].upsamplers[0]    │    (which ones depends on `mode`)
   └─ up_block[3] (no upsampler) ──┘
   │
   ▼
HR image
```

---

## 3. The FGA Module and Injection Mechanism

### 3.1 `FGA` (`fga/archs/fga_arch.py`)

```python
x = self.embed(x)                        # conv 3×3: decoder channels (512/256) → 64
x = self.coattn(x, self.upsample(x))     # SubPixelMLP (×2), then cross-resolution attention
x = self.unembed(x)                      # conv 3×3: 64 → decoder channels
```

- **`SubPixelMLP`** expands each LR feature position into 2×2 HR positions (initial guess).
- **`CAL` / `OWXRA`** — each HR position (query) attends to a **5×5 LR neighbourhood**
  (key/value) and learns how to assemble fine detail from it. With `window_size=1` and
  `overlap_ratio=4`, every LR position yields 4 queries × 25 keys, so cost is linear in image
  size (see [`COMPLEXITY.md`](COMPLEXITY.md) §3).

"Fourier" refers to how FGA is **trained** (the spectral loss in §6.3), not to an FFT inside
the module.

### 3.2 `FGAUpsample2D` (`fga_upsampler.py`)

Wraps an existing diffusers `Upsample2D`:

```python
def forward(self, hidden_states, output_size=None, *args, **kwargs):
    base = self.orig(hidden_states, output_size, *args, **kwargs)   # frozen
    if self.gain == 0.0:
        return base                                                 # exact baseline
    delta = self.fga(hidden_states.to(fga_dtype))                   # trainable, float32
    return base + self.gain * delta.to(base.dtype)
```

- The original upsampler's parameters are frozen (`requires_grad_(False)`) in the constructor.
- `fga.unembed` is zero-initialized, so `delta == 0` until training moves it.
- FGA always runs in **float32**, converting at the module boundary, because its softmax
  attention and LayerNorm are unstable in half precision. The frozen `base` path may run in
  fp16 during InvSR inference.
- `gain` is a plain float, not a parameter or buffer, so it never enters the checkpoint.
  Training always uses `gain = 1.0`.

### 3.3 `inject_fga` (`patch_decoder.py`)

```python
inject_fga(vae, mode="partial", inner_dim=64, gain=1.0) -> list[Parameter]
```

It enumerates every `(block_index, upsampler_index)` pair in `vae.decoder.up_blocks`, selects a
subset according to `mode`, replaces each with an `FGAUpsample2D` (cast to float32), and
returns the newly created trainable parameters.

| `mode` | Upsamplers patched | Purpose |
|---|---|---|
| `"none"` | none — returns `[]` immediately | Baseline / control condition |
| `"partial"` | **last one only** (`targets[-1:]`) | Cheapest variant; acts at the highest resolution |
| `"full"` | **all three** upsamplers | Maximum capacity; multi-scale correction |

The returned list is what `train_fga.py` hands to the optimizer. At inference time it is
discarded.

> **Ablation note.** `partial` vs `full` is hypothesis H3: does correcting only the final
> upsampling stage capture most of the gain? Result: yes, and `partial` is better on the
> highest band (FRC-64 TOP25) and on RealSR-V3 — see `RESULTS.md`.

---

## 4. Environment

```bash
conda create -n invsr python=3.10
conda activate invsr
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install -U xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[torch]"
pip install -r requirements.txt
pip install lpips        # required for --w_lpips > 0 or --select_by lpips
```

All commands below are run **from the repository root**. The reported runs used Modal
([`MODAL.md`](MODAL.md)), which wraps exactly these scripts.

---

## 5. Stage 0–1 — Pairs and Latent Cache

### 5.1 `make_pairs.py` — LR/GT pairs

InvSR synthesises degradations on the fly and never writes LR images. The cache stage needs
static pairs, so `make_pairs.py` runs **InvSR's own** `RealESRGANDataset` degradation (blur,
noise, JPEG, resize) and writes lossless PNGs. The degradation protocol therefore stays
identical to InvSR.

```bash
python fga_integration/make_pairs.py \
  --hr_dir data/source_hr --out_dir data/pairs \
  --gt_size 512 --draws 1
```

`--draws N` writes N independent degradations per HR image (`<scene>_d<k>.png`). The reported
`mix40k` data uses 20,000 LSDIR + 20,000 FFHQ with `--draws 1`; the earlier `mix` data used
5,000 + 5,000 with `--draws 4`. `--gt_size 512` makes `--crop 256` in training a real random
crop.

### 5.2 `cache_latents.py` — latents

Because the entire InvSR backbone is frozen, the latent produced for a given LR image never
changes across training iterations. Caching turns FGA training into a cheap
`latent → HR pixels` task.

```bash
# verify first: asserts the latent shape is (1, 4, H/8, W/8)
python fga_integration/cache_latents.py \
  --cfg_path configs/sample-sd-turbo.yaml \
  --lr_dir data/pairs/lr --gt_dir data/pairs/gt \
  --out_dir data/cache/steps1 --num_steps 1 --limit 4
```

The pipeline is called with `output_type="latent"`, stopping just before VAE decoding.

```
data/cache/steps1/
├── latent/ <name>.npy   (4, h, w)   float16
└── gt/     <name>.npy   (3, H, W)   float16, range [0, 1]
```

Writes are atomic (temp file + `os.replace`), and on restart each pair is checked for
**integrity**, not mere existence, so a run interrupted mid-write is repaired rather than
silently skipped. **One cache directory is shared by both `partial` and `full`** — do not
regenerate it between variants.

---

## 6. Stage 2 — Train FGA

### 6.1 What the script does

1. Loads **only** `AutoencoderKL` (float32) — no U-Net, no noise predictor.
2. Freezes the entire VAE, calls `inject_fga`, and re-enables grad on FGA parameters only.
3. Prints the trainable parameter count and its share of the VAE.
4. Enables decoder gradient checkpointing.
5. Trains with AdamW, linear warmup + cosine decay, gradient clipping, and `autocast` mixed
   precision (weights stay float32). The loss is computed in float32 because FFT is unstable
   at half precision.
6. Validates every `--val_every` steps on a held-out split and keeps the best checkpoint
   according to `--select_by`.

### 6.2 Train/validation split

`--split_by scene` (default) holds out the first `--val_scenes` sorted **scenes** together with
all their degradation draws. The split is therefore stable when `--draws` changes, and no scene
appears in both sets. `--split_by name` (first `--val_size` filenames) is kept only to
reproduce old runs; it shifts when `--draws` changes.

### 6.3 Loss function

`FGALoss` (`losses.py`):

```
L_total = w_pixel · L_pixel + w_freq · L_freq [+ w_lpips · L_LPIPS] [+ w_sharp · L_sharp] [+ w_gan · L_GAN]
```

| Term | `freq_mode` / flag | What it supervises |
|---|---|---|
| `L_pixel` | `--pixel_type l1\|l2` | pixel values, in `[-1, 1]` space |
| `L_freq` | `full` | L1 on the complex FFT difference. Phase-sensitive and, by Parseval, equivalent to a pixel loss — it rewards **blurring** misaligned detail |
| | `highpass` | as `full`, restricted to frequencies above `--freq_cutoff` |
| | **`magnitude`** | L1 on the FFT **magnitude** above `--freq_cutoff` (fraction of Nyquist). Phase is discarded, so the loss rises when high-band energy falls below GT — blurring is no longer a cheap way out. **Used in v2.1** |
| `L_LPIPS` | `--lpips_net alex\|vgg` | perceptual distance to GT |
| `L_sharp` | `--w_sharp`, `--sharp_ratio` | one-sided Laplacian-energy deficit; experimental, unused in v2.1 |
| `L_GAN` | `--w_gan` (`discriminator.py`) | PatchGAN hinge loss; experimental, unused in v2.1 |

Monitoring metrics: `psnr` (data range 2.0), LPIPS, `laplacian_var`, and `spectral_consistency`.

### 6.4 The reported configuration (v2.1)

The results in `RESULTS.md` use this recipe. It was run through Modal; `train_fga.py` script
defaults differ (see §6.5).

| Setting | Value |
|---|---|
| Loss | `w_pixel 0.1` (L1) + `w_freq 2.0` (`magnitude`, `freq_cutoff 0.5`) + `w_lpips 2.0` (`vgg`) |
| GAN / sharpness | off (`w_gan 0`, `w_sharp 0`) |
| Optimisation | 10,000 iters, `batch 1 × accum 4`, crop 256, AdamW `lr 1e-4`, `weight_decay 0.01`, warmup 500, `grad_clip 1.0`, bf16 |
| Split | `split_by scene`, `val_scenes 20` |
| Checkpoint selection | `select_by lpips` |
| Seed | 123456 |

Modal equivalent (tag `v2.1m40` = this recipe on `mix40k`):

```bash
modal run --detach modal_train.py::train --mode partial --data-tag mix40k --tag v2.1m40 \
  --w-pixel 0.1 --w-freq 2.0 --w-lpips 2.0 --lpips-net vgg --freq-cutoff 0.5 --val-scenes 20
```

Repeat with `--mode full`. The archived `config.json` of both runs
(`experiments/fga_{partial,full}_v2.1m40/config.json`, commit `66600cb7`) has been checked
against the table above and matches on every field; the two files differ only in `mode` and
`out_dir`. Data: `/vol/cache_mix40k/steps1`.

| Run | FGA parameters | Best checkpoint (val LPIPS) | Val PSNR / LPIPS at best |
|---|---|---|---|
| `partial_v2.1m40` | 595,876 | step 8,500 | 25.04 dB / 0.2750 |
| `full_v2.1m40` | 2,377,964 | step 10,000 (last) | 25.13 dB / 0.2634 |

Inference loads `fga_<mode>_best.pth`. For `full` the best checkpoint is the final step, so
validation LPIPS was still improving at 10,000 iterations.

**LPIPS ablation (`v2.1m40nolp`).** LPIPS is both a loss term and a primary evaluation metric,
so the recipe is retrained without it: `--w-lpips 0` and `--select-by loss` (validation loss =
L1 + frequency), everything else identical to `v2.1m40`. LPIPS then touches neither training
nor checkpoint selection. Two settings change at once (loss and selection), which must be stated
when reporting. Commands: `MODAL.md` §10e.

**Why these choices.** `freq_mode=full` and `select_by=psnr` (the script defaults) produce a
model *smoother* than the baseline: the phase-sensitive loss damps detail that is plausible but
not pixel-aligned, and PSNR selection picks the smoothest checkpoint. `magnitude` +
`select_by lpips` + LPIPS-VGG remove both pulls toward blur; the low `w_pixel` stops L1 from
dominating.

### 6.5 CLI arguments of `train_fga.py`

| Flag | Script default | v2.1 | Notes |
|---|---|---|---|
| `--data_dir` | *required* | | output of `cache_latents.py` |
| `--mode` | `partial` | both | `partial` \| `full` |
| `--split_by` / `--val_scenes` | `scene` / `8` | `scene` / `20` | §6.2 |
| `--crop` | `0` (full image) | `256` | must be a multiple of 8; makes `--batch > 1` legal |
| `--inner_dim` | `64` | `64` | lower to `32` if VRAM-constrained |
| `--iters` | `20000` | `10000` | optimizer steps (each = `--accum` micro-steps) |
| `--batch` / `--accum` | `1` / `8` | `1` / `4` | effective batch = `batch × accum` |
| `--lr` / `--warmup` | `1e-4` / `500` | same | cosine decay after warmup |
| `--amp` | `bf16` | `bf16` | `off` \| `fp16` \| `bf16` |
| `--pixel_type` / `--w_pixel` | `l1` / `1.0` | `l1` / `0.1` | |
| `--freq_mode` / `--w_freq` / `--freq_cutoff` | `full` / `0.1` / `0.25` | `magnitude` / `2.0` / `0.5` | §6.3 |
| `--w_lpips` / `--lpips_net` | `0.0` / `alex` | `2.0` / `vgg` | |
| `--w_sharp` / `--sharp_ratio` | `0.0` / `1.0` | off | |
| `--w_gan` / `--d_lr` / `--d_base` / `--gan_start` | `0.0` / `1e-4` / `64` / `1000` | off | |
| `--select_by` | `psnr` | `lpips` | `psnr` \| `lpips` \| `loss` \| `sharp` |
| `--val_every` / `--save_every` | `1000` / `2000` | `500` / `500` | |
| `--seed` | `123456` | `123456` | **keep identical across variants** |
| `--out_dir` | *required* | | receives checkpoints, `config.json`, `history.json` |

Both variants **must** use identical data, iterations, seed, optimiser settings, and loss
weights. The only permitted difference is `--mode`.

### 6.6 Outputs

```
experiments/fga_partial_<tag>/
├── config.json               full argparse snapshot — cite this in the thesis
├── history.json              per-step training + validation log
├── fga_partial_best.pth      best by --select_by ← used for evaluation
├── fga_partial_last.pth      periodic checkpoint
└── fga_partial_final.pth     end of training
```

Checkpoints contain **only** keys matching `".fga."`, plus `mode`, `inner_dim`, `step`, and
`metrics`.

---

## 7. Stage 3 — Inference Integration

### 7.1 Sampler hook (`sampler_invsr.py`)

At the end of `BaseSampler.build_model()`:

- `fga_mode == "none"` → `inject_fga(..., mode="none")`, i.e. plain InvSR.
- otherwise → load `fga_ckpt`, assert its `mode` matches, call `inject_fga` with the
  checkpoint's `inner_dim` and the configured `fga_gain`, then
  `vae.load_state_dict(state_dict, strict=False)`.

Two assertions guard the load: no **unexpected** keys, and no FGA key left **missing**. Without
trained weights the zero-initialised `unembed` would make the output identical to baseline, so
a silent no-op here would invalidate the experiment.

### 7.2 CLI flags (`inference_invsr.py`)

| Flag | Meaning |
|---|---|
| `--fga_mode none\|partial\|full` | overrides `fga_mode` in the YAML |
| `--fga_ckpt <path>` | trained checkpoint (`*_best.pth`) |
| `--fga_gain <float>` | residual scale: `1.0` as trained, `0.0` exact baseline, negative = reversed correction |

```bash
python inference_invsr.py -i <lq_dir> -o <out_dir> -n 1 \
  --fga_mode partial --fga_ckpt experiments/fga_partial_v2.1m40/fga_partial_best.pth \
  --color_fix wavelet
```

The CLI wins over the YAML, so one config serves baseline and both variants.

### 7.3 Precision and memory

- The SD-Turbo pipeline runs in fp16; FGA stays float32 (§3.2). The resulting precision gap in
  the `base` path is shared by baseline and FGA runs.
- Inputs larger than 128 px LR are processed as 128-px patches (stride 64), 8 at a time. In
  float32, `full` at this size exceeds a 24 GB L4; use a 48 GB GPU (`IFGA_GPU=L40S`, see
  `MODAL.md` §10c). `partial` fits on an L4.

---

## 8. Experiment Matrix

| Run | `fga_mode` | Status |
|---|---|---|
| Baseline | `none` | done — 1 step, 3 test sets; reproduces InvSR paper (`out/figures/baseline_vs_paper.md`) |
| FGA-partial (`v2.1m40`) | `partial` | done — 1 step, 3 test sets |
| FGA-full (`v2.1m40`) | `full` | done — 1 step, 3 test sets |
| FGA-partial / full without LPIPS (`v2.1m40nolp`) | `partial`, `full` | done — LPIPS ablation, 1 step, 3 test sets (`MODAL.md` §10e) |
| `gain` sweep −0.5 / 0.5 / 1.5 | `partial` | done — RealSR-V3 (`out/stat_RealSR-V3_gain.md`) |
| VAE round-trip, DIV2K | all | done — `out/roundtrip_DIV2K/` |
| Overhead (GFLOPs, latency, peak VRAM) | all | done — L40S (`out/overhead_v2.1m40/overhead.md`) |
| Sampling steps 3 / 5 (H2) | `none`, `partial`, `full` | done — ImageNet-Test and RealSR-V3, 1-step checkpoints reused; HF gain does not carry over (`out/stat_<Set>_s3.md`, `_s5.md`; `RESULTS.md` §Sampling 3 dan 5 langkah) |
| Second training seed | `partial`, `full` | done — `--seed 2026`, tag `v2.1m40seed2`, 1-step ImageNet-Test and RealSR-V3; verdicts stable, FRC-64 TOP25 magnitude seed-sensitive (`out/stat_<Set>_seed.md`, `_<mode>_seed2vs1.md`; `RESULTS.md` §Variasi antar-seed) |

Evaluation sets: ImageNet-Test (3,000), RealSR-V3 (100), RealSet80 (80). Use
`--color_fix wavelet` on ImageNet-Test and RealSR-V3, none on RealSet80 (InvSR protocol).

Per run, report PSNR, SSIM, LPIPS (VGG and AlexNet), FRC (bands and FRC-64), CLIPIQA, MUSIQ,
MANIQA (RealSet80), and paired statistical tests (`scripts/stat_tests.py`). Results and
discussion: `RESULTS.md`; thesis draft: `docs/BAB3.md`.

---

## 9. Verification Checklist

The automated gates on Modal (`MODAL.md` §7–§10) cover these:

- [x] Latent shape `(1, 4, H/8, W/8)` asserted by `cache_latents.py`.
- [x] Latent scaling round-trips (`gate_roundtrip`): `cache_latents.py` stores the raw latent;
      `train_fga.py` divides by `vae.config.scaling_factor` before decoding.
- [x] Trainable parameter count non-zero and `full > partial` (`gate2`).
- [x] Untrained FGA output bit-identical to baseline (`gate2`).
- [x] Trained FGA output differs from baseline, and `partial != full` (`gate_diff`).
- [x] Checkpoint loading in the inference path (§7.1).

Minor: `torch.cuda.amp.GradScaler` is deprecated in favour of `torch.amp.GradScaler("cuda")`;
it is only active for `--amp fp16`.

---

## 10. Reproducibility

Every run writes `config.json` (complete argparse namespace, including the seed). Archive
`config.json` and `history.json` with each checkpoint — together they reproduce and defend the
reported numbers.

The scene-based split is deterministic (first `--val_scenes` sorted scenes) and identical
between `partial` and `full` trained on the same cache.
