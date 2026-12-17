# Uji statistik berpasangan — kondisi vs baseline

- Baseline: `out/metrics_RealSR-V3_full_v2.1m40_s1_wavelet.csv`
- Unit analisis: **scene** (n = 100)
- Uji utama: **wilcoxon** | koreksi: Bonferroni dan Benjamini-Hochberg (keluarga: all, jumlah uji m = 12) | alpha = 0.05
- CI-t: distribusi-t pada selisih. CI-boot: persentil, 10000 resample, seed 0
- Selisih = kondisi − baseline. Vonis memakai q-BH dan arah metrik (LPIPS/NIQE/DISTS/PI lebih rendah = lebih baik).

## full_seed2

| Metrik | Baseline | Kondisi | Δ | Δ% | CI-t 95% | CI-boot 95% | p t | p Wilcoxon | p Bonf. | q BH | dz | win | Vonis |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| PSNR | 22.8235 | 22.8907 | +0.0673 | +0.3% | [+0.0494, +0.0851] | [+0.0497, +0.0846] | <0,0001 | <0,0001 | <0,0001 | <0,0001 | 0.75 | 84% | **lebih baik** |
| SSIM | 0.7291 | 0.7316 | +0.0025 | +0.3% | [+0.0018, +0.0031] | [+0.0018, +0.0031] | <0,0001 | <0,0001 | <0,0001 | <0,0001 | 0.77 | 88% | **lebih baik** |
| LPIPS_VGG | 0.3912 | 0.3906 | -0.0006 | -0.2% | [-0.0012, -0.0000] | [-0.0012, -0.0000] | 0,0469 | 0,1638 | 1,0000 | 0,1638 | -0.20 | 52% | **tidak berbeda nyata** |
| LPIPS_ALEX | 0.3063 | 0.3054 | -0.0008 | -0.3% | [-0.0015, -0.0002] | [-0.0015, -0.0002] | 0,0099 | 0,0103 | 0,1238 | 0,0138 | -0.26 | 61% | **lebih baik** |
| FRC_AUC | 0.3854 | 0.3871 | +0.0018 | +0.5% | [+0.0013, +0.0023] | [+0.0013, +0.0023] | <0,0001 | <0,0001 | <0,0001 | <0,0001 | 0.68 | 79% | **lebih baik** |
| FRC_LOW | 0.7679 | 0.7683 | +0.0003 | +0.0% | [+0.0001, +0.0006] | [+0.0001, +0.0006] | 0,0209 | 0,0421 | 0,5058 | 0,0506 | 0.23 | 58% | **tidak berbeda nyata** |
| FRC_MID | 0.2372 | 0.2394 | +0.0022 | +0.9% | [+0.0014, +0.0029] | [+0.0014, +0.0029] | <0,0001 | <0,0001 | <0,0001 | <0,0001 | 0.58 | 77% | **lebih baik** |
| FRC_HIGH | 0.1529 | 0.1557 | +0.0028 | +1.8% | [+0.0019, +0.0038] | [+0.0019, +0.0038] | <0,0001 | <0,0001 | <0,0001 | <0,0001 | 0.59 | 74% | **lebih baik** |
| FRC64_AUC | 0.2371 | 0.2394 | +0.0023 | +1.0% | [+0.0016, +0.0030] | [+0.0016, +0.0030] | <0,0001 | <0,0001 | <0,0001 | <0,0001 | 0.63 | 74% | **lebih baik** |
| FRC64_TOP25 | 0.1592 | 0.1609 | +0.0017 | +1.1% | [+0.0005, +0.0029] | [+0.0005, +0.0029] | 0,0053 | 0,0008 | 0,0100 | 0,0014 | 0.28 | 66% | **lebih baik** |
| CLIPIQA | 0.6631 | 0.6622 | -0.0009 | -0.1% | [-0.0040, +0.0022] | [-0.0039, +0.0022] | 0,5542 | 0,1218 | 1,0000 | 0,1329 | -0.06 | 41% | **tidak berbeda nyata** |
| MUSIQ | 68.9233 | 68.7635 | -0.1598 | -0.2% | [-0.3212, +0.0017] | [-0.3064, +0.0074] | 0,0524 | 0,0009 | 0,0113 | 0,0014 | -0.20 | 37% | **lebih buruk** |

Win = persentase unit yang membaik pada kondisi ini. dz = ukuran efek berpasangan (|dz| ≈ 0,2 kecil, 0,5 sedang, 0,8 besar).
