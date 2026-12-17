# Uji statistik berpasangan — kondisi vs baseline

- Baseline: `out/metrics_RealSR-V3_partial_v2.1m40_s1_wavelet.csv`
- Unit analisis: **scene** (n = 100)
- Uji utama: **wilcoxon** | koreksi: Bonferroni dan Benjamini-Hochberg (keluarga: all, jumlah uji m = 12) | alpha = 0.05
- CI-t: distribusi-t pada selisih. CI-boot: persentil, 10000 resample, seed 0
- Selisih = kondisi − baseline. Vonis memakai q-BH dan arah metrik (LPIPS/NIQE/DISTS/PI lebih rendah = lebih baik).

## partial_seed2

| Metrik | Baseline | Kondisi | Δ | Δ% | CI-t 95% | CI-boot 95% | p t | p Wilcoxon | p Bonf. | q BH | dz | win | Vonis |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| PSNR | 23.0970 | 23.1050 | +0.0079 | +0.0% | [-0.0042, +0.0201] | [-0.0043, +0.0196] | 0,1978 | 0,0360 | 0,4315 | 0,0572 | 0.13 | 59% | **tidak berbeda nyata** |
| SSIM | 0.7306 | 0.7311 | +0.0004 | +0.1% | [-0.0000, +0.0009] | [-0.0000, +0.0009] | 0,0561 | 0,0144 | 0,1723 | 0,0287 | 0.19 | 59% | **lebih baik** |
| LPIPS_VGG | 0.3931 | 0.3933 | +0.0001 | +0.0% | [-0.0003, +0.0005] | [-0.0002, +0.0005] | 0,5172 | 0,8018 | 1,0000 | 0,8018 | 0.06 | 50% | **tidak berbeda nyata** |
| LPIPS_ALEX | 0.3010 | 0.3013 | +0.0003 | +0.1% | [-0.0002, +0.0008] | [-0.0002, +0.0008] | 0,2004 | 0,0907 | 1,0000 | 0,1209 | 0.13 | 42% | **tidak berbeda nyata** |
| FRC_AUC | 0.3843 | 0.3837 | -0.0005 | -0.1% | [-0.0009, -0.0001] | [-0.0009, -0.0001] | 0,0087 | 0,0056 | 0,0677 | 0,0135 | -0.27 | 36% | **lebih buruk** |
| FRC_LOW | 0.7636 | 0.7635 | -0.0001 | -0.0% | [-0.0004, +0.0001] | [-0.0004, +0.0001] | 0,2211 | 0,2508 | 1,0000 | 0,3010 | -0.12 | 47% | **tidak berbeda nyata** |
| FRC_MID | 0.2321 | 0.2319 | -0.0002 | -0.1% | [-0.0008, +0.0004] | [-0.0008, +0.0004] | 0,5177 | 0,7310 | 1,0000 | 0,7974 | -0.06 | 50% | **tidak berbeda nyata** |
| FRC_HIGH | 0.1590 | 0.1577 | -0.0013 | -0.8% | [-0.0020, -0.0006] | [-0.0020, -0.0006] | 0,0006 | 0,0001 | 0,0017 | 0,0008 | -0.35 | 30% | **lebih buruk** |
| FRC64_AUC | 0.2386 | 0.2378 | -0.0008 | -0.3% | [-0.0014, -0.0003] | [-0.0014, -0.0003] | 0,0045 | 0,0028 | 0,0341 | 0,0085 | -0.29 | 36% | **lebih buruk** |
| FRC64_TOP25 | 0.1708 | 0.1688 | -0.0020 | -1.2% | [-0.0031, -0.0009] | [-0.0031, -0.0009] | 0,0005 | 0,0005 | 0,0056 | 0,0019 | -0.36 | 34% | **lebih buruk** |
| CLIPIQA | 0.6538 | 0.6632 | +0.0094 | +1.4% | [+0.0069, +0.0119] | [+0.0069, +0.0118] | <0,0001 | <0,0001 | <0,0001 | <0,0001 | 0.75 | 79% | **lebih baik** |
| MUSIQ | 69.4878 | 69.3600 | -0.1279 | -0.2% | [-0.2261, -0.0296] | [-0.2287, -0.0362] | 0,0112 | 0,0381 | 0,4577 | 0,0572 | -0.26 | 42% | **tidak berbeda nyata** |

Win = persentase unit yang membaik pada kondisi ini. dz = ukuran efek berpasangan (|dz| ≈ 0,2 kecil, 0,5 sedang, 0,8 besar).
