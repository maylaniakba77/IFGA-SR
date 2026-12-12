# Uji statistik berpasangan — kondisi vs baseline

- Baseline: `out/metrics_RealSet80_baseline_s1.csv`
- Unit analisis: **scene** (n = 80)
- Uji utama: **wilcoxon** | koreksi: Bonferroni dan Benjamini-Hochberg (keluarga: all, jumlah uji m = 12) | alpha = 0.05
- CI-t: distribusi-t pada selisih. CI-boot: persentil, 10000 resample, seed 0
- Selisih = kondisi − baseline. Vonis memakai q-BH dan arah metrik (LPIPS/NIQE/DISTS/PI lebih rendah = lebih baik).

## partial

| Metrik | Baseline | Kondisi | Δ | Δ% | CI-t 95% | CI-boot 95% | p t | p Wilcoxon | p Bonf. | q BH | dz | win | Vonis |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| CLIPIQA | 0.7271 | 0.6879 | -0.0393 | -5.4% | [-0.0482, -0.0303] | [-0.0482, -0.0305] | <0,0001 | <0,0001 | <0,0001 | <0,0001 | -0.98 | 12% | **lebih buruk** |
| MUSIQ | 69.7983 | 69.9139 | +0.1156 | +0.2% | [-0.2411, +0.4722] | [-0.2505, +0.4526] | 0,5209 | 0,2324 | 1,0000 | 0,2535 | 0.07 | 57% | **tidak berbeda nyata** |
| MANIQA | 0.4656 | 0.4443 | -0.0214 | -4.6% | [-0.0299, -0.0129] | [-0.0299, -0.0131] | <0,0001 | <0,0001 | 0,0001 | <0,0001 | -0.56 | 28% | **lebih buruk** |

## full

| Metrik | Baseline | Kondisi | Δ | Δ% | CI-t 95% | CI-boot 95% | p t | p Wilcoxon | p Bonf. | q BH | dz | win | Vonis |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| CLIPIQA | 0.7271 | 0.7055 | -0.0216 | -3.0% | [-0.0312, -0.0120] | [-0.0311, -0.0122] | <0,0001 | <0,0001 | 0,0004 | <0,0001 | -0.50 | 29% | **lebih buruk** |
| MUSIQ | 69.7983 | 69.4279 | -0.3704 | -0.5% | [-0.7541, +0.0132] | [-0.7431, +0.0037] | 0,0582 | 0,0213 | 0,2559 | 0,0284 | -0.21 | 35% | **lebih buruk** |
| MANIQA | 0.4656 | 0.4580 | -0.0076 | -1.6% | [-0.0180, +0.0028] | [-0.0179, +0.0025] | 0,1477 | 0,0970 | 1,0000 | 0,1164 | -0.16 | 36% | **tidak berbeda nyata** |

## partial_nolp

| Metrik | Baseline | Kondisi | Δ | Δ% | CI-t 95% | CI-boot 95% | p t | p Wilcoxon | p Bonf. | q BH | dz | win | Vonis |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| CLIPIQA | 0.7271 | 0.6865 | -0.0407 | -5.6% | [-0.0504, -0.0310] | [-0.0503, -0.0312] | <0,0001 | <0,0001 | <0,0001 | <0,0001 | -0.93 | 15% | **lebih buruk** |
| MUSIQ | 69.7983 | 68.9508 | -0.8475 | -1.2% | [-1.3193, -0.3757] | [-1.3256, -0.4100] | 0,0006 | 0,0005 | 0,0055 | 0,0008 | -0.40 | 35% | **lebih buruk** |
| MANIQA | 0.4656 | 0.4523 | -0.0134 | -2.9% | [-0.0233, -0.0034] | [-0.0231, -0.0036] | 0,0090 | 0,0103 | 0,1234 | 0,0154 | -0.30 | 39% | **lebih buruk** |

## full_nolp

| Metrik | Baseline | Kondisi | Δ | Δ% | CI-t 95% | CI-boot 95% | p t | p Wilcoxon | p Bonf. | q BH | dz | win | Vonis |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| CLIPIQA | 0.7271 | 0.6481 | -0.0791 | -10.9% | [-0.0931, -0.0650] | [-0.0929, -0.0653] | <0,0001 | <0,0001 | <0,0001 | <0,0001 | -1.25 | 5% | **lebih buruk** |
| MUSIQ | 69.7983 | 67.1735 | -2.6248 | -3.8% | [-3.9739, -1.2757] | [-4.1169, -1.4753] | 0,0002 | <0,0001 | 0,0001 | <0,0001 | -0.43 | 35% | **lebih buruk** |
| MANIQA | 0.4656 | 0.4659 | +0.0003 | +0.1% | [-0.0110, +0.0115] | [-0.0108, +0.0114] | 0,9608 | 0,7407 | 1,0000 | 0,7407 | 0.01 | 46% | **tidak berbeda nyata** |

Win = persentase unit yang membaik pada kondisi ini. dz = ukuran efek berpasangan (|dz| ≈ 0,2 kecil, 0,5 sedang, 0,8 besar).
