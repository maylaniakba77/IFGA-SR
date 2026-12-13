# Reproduksi baseline InvSR 1 langkah terhadap paper (PLAN 2.1, Bab III 3.1)

Sumber angka paper: Yue, Liao, Loy, *Arbitrary-steps Image Super-resolution via
Diffusion Inversion*, CVPR 2025, arXiv 2412.09013v2, Tabel 2 (ImageNet-Test, RealSR)
dan Tabel 3 (RealSet80), baris "InvSR-1 (Ours)". Angka disalin dari PDF v2.

Baseline kita: `inference_invsr.py` tanpa FGA, 1 langkah (timestep 200), chopping 128
(default repo), VAE fp16, color fix `wavelet` untuk ImageNet-Test dan RealSR-V3,
tanpa color fix untuk RealSet80 (README InvSR). Metrik dari `scripts/cal_metrics_ref.py`
dan `cal_metrics_nonref.py` (pyiqa; PSNR/SSIM pada kanal Y YCbCr seperti paper).
Nilai per gambar: `out/metrics_<set>_baseline_s1[_wavelet].csv`.

NIQE dan PI tidak kita hitung, sehingga tidak dibandingkan. MANIQA kita tidak ada di paper.

## ImageNet-Test (3.000 citra, LR 128 → 512)

| Metrik | Paper | Kita | Selisih |
|---|---|---|---|
| PSNR ↑ | 24.14 | 24.1405 | +0.00 |
| SSIM ↑ | 0.6789 | 0.6789 | 0.0000 |
| LPIPS ↓ | 0.2517 | 0.2518 (Alex) | +0.0001 |
| CLIPIQA ↑ | 0.7093 | 0.7094 | +0.0001 |
| MUSIQ ↑ | 72.2900 | 72.2918 | +0.0018 |

Reproduksi tepat sampai digit terakhir yang dicetak. LPIPS paper cocok dengan backbone
AlexNet (LPIPS VGG kita 0.3422), jadi LPIPS paper disimpulkan memakai AlexNet. Paper sendiri
tidak menyebut backbone-nya.

## RealSR-V3 (100 citra, 50 Canon + 50 Nikon)

| Metrik | Paper | Kita | Selisih |
|---|---|---|---|
| PSNR ↑ | 24.50 | 22.61 | −1.89 |
| SSIM ↑ | 0.7262 | 0.7114 | −0.0148 |
| LPIPS ↓ | 0.2872 | 0.3067 (Alex) | +0.0195 |
| CLIPIQA ↑ | 0.6918 | 0.6885 | −0.0033 |
| MUSIQ ↑ | 67.4586 | 68.0342 | +0.5756 |

Metrik tanpa referensi dekat dengan paper, tetapi metrik berreferensi tidak. Yang sudah
diperiksa:

- **Sumber data sama.** README InvSR menunjuk RealSRV3 dari `csjcai/RealSR`, arsip yang
  sama yang disusun `scripts/prepare_realsr.py` (LR = HR/4, dipakai apa adanya).
- **Bukan salah alignment.** Pencarian geser GT ±6 px pada PSNR-Y (tepi 8 px dibuang)
  menaikkan rerata hanya dari 22.639 ke 22.665 dB; 73 dari 100 citra paling cocok tanpa
  geser.
- **Setelan inferensi sama dengan default repo publik** (chopping 128, stride 0,5,
  bobot Gaussian, `chopping_bs` 8).

Perbedaan yang tersisa antara kedua set: ImageNet-Test diproses sebagai satu patch,
sedangkan LR RealSR (mis. 350 × 250) dipecah oleh chopping. Dugaan kami, angka RealSR di
paper dihasilkan dengan setelan atau versi kode yang berbeda dari repo publik. Dugaan ini
belum diuji. Isu publik repo InvSR tidak membahas selisih ini.

Selisih ini tidak memengaruhi perbandingan FGA. Baseline dan FGA memakai pipeline, data,
dan metrik yang identik, sehingga yang dibandingkan hanya efek FGA.

## RealSet80 (80 citra, tanpa GT, tanpa color fix)

| Metrik | Paper | Kita | Selisih |
|---|---|---|---|
| CLIPIQA ↑ | 0.7291 | 0.7271 | −0.0020 |
| MUSIQ ↑ | 69.8055 | 69.7983 | −0.0072 |

Reproduksi dalam ±0,01 pada skala masing-masing.
