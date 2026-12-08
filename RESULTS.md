# Hasil Evaluasi — InvSR + FGA

Hasil utama penelitian: integrasi Fourier-Guided Attention (FGA) pada decoder VAE
InvSR, dievaluasi pada tiga set uji eksternal sesuai protokol InvSR
(ImageNet-Test, RealSR-V3, RealSet80) dengan uji statistik berpasangan.

Dokumen pendamping: [`TRAINING.md`](TRAINING.md) (desain dan alasan tiap komponen
loss), [`COMPLEXITY.md`](COMPLEXITY.md) (analisis kompleksitas), dan
[`MODAL.md`](MODAL.md) (cara menjalankan ulang).

---

## Ringkasan

Model `v2.1m40` (dilatih pada 20.000 LSDIR + 20.000 FFHQ), 1 langkah sampling,
selisih terhadap baseline InvSR. ✓ = signifikan lebih baik, ✗ = signifikan lebih
buruk, ≈ = tidak berbeda nyata (Wilcoxon, q-BH < 0,05).

| Metrik | ImageNet-Test partial | ImageNet-Test full | RealSR-V3 partial | RealSR-V3 full | RealSet80 partial | RealSet80 full |
|---|---|---|---|---|---|---|
| PSNR ↑ | +1,26 dB ✓ | **+1,31 dB** ✓ | **+0,49 dB** ✓ | +0,22 dB ✓ | — | — |
| SSIM ↑ | +0,029 ✓ | **+0,034** ✓ | **+0,019** ✓ | +0,018 ✓ | — | — |
| LPIPS-VGG ↓ | −4,3% ✓ | **−5,5%** ✓ | −3,1% ✓ | **−3,5%** ✓ | — | — |
| LPIPS-ALEX ↓ | **−5,4%** ✓ | −4,5% ✓ | **−1,9%** ✓ | −0,2% ≈ | — | — |
| FRC-AUC ↑ | +4,9% ✓ | **+5,3%** ✓ | +3,4% ✓ | **+3,7%** ✓ | — | — |
| **FRC pita tinggi** ↑ | **+9,7%** ✓ | +4,7% ✓ | **+9,7%** ✓ | +5,5% ✓ | — | — |
| CLIPIQA ↑ | −9,3% ✗ | −7,0% ✗ | −5,0% ✗ | −3,7% ✗ | −5,4% ✗ | −3,0% ✗ |
| MUSIQ ↑ | +0,1% ✓ | −1,2% ✗ | **+2,1%** ✓ | +1,3% ✓ | +0,2% ≈ | −0,5% ✗ |
| MANIQA ↑ | — | — | — | — | −4,6% ✗ | −1,6% ≈ |

Tiga kesimpulan utama:

1. **Fidelitas rekonstruksi naik secara konsisten dan signifikan**, termasuk pada
   foto kamera nyata (RealSR-V3) yang degradasinya tidak pernah dilihat saat
   training. Perbaikan ini muncul di semua metrik referensi, dengan efek besar
   (|dz| umumnya 0,6–1,9).
2. **Pita frekuensi tinggi, sasaran rancangan FGA, membaik signifikan** pada
   kedua set ber-GT. Konfigurasi `partial` memberi kenaikan terbesar (+9,7%).
3. **Biayanya penurunan CLIPIQA di semua set dan kedua mode**, sedangkan metrik
   tanpa-referensi lain tidak konsisten. Ini trade-off distorsi–persepsi: keluaran
   lebih setia ke ground truth, tetapi kurang "generatif" menurut CLIPIQA.

---

## Protokol evaluasi

### Model

| | |
|---|---|
| Backbone | SD-Turbo + noise predictor InvSR (`noise_predictor_sd_turbo_v5.pth`), **seluruhnya dibekukan** |
| Modul dilatih | FGA saja, di decoder VAE (`partial`: upsampler terakhir; `full`: ketiga upsampler) |
| Data latih | 20.000 LSDIR + 20.000 FFHQ (tag `mix40k`), 1 undian degradasi Real-ESRGAN per citra |
| Konfigurasi latih | resep v2.1: L1 (w 0,1) + loss frekuensi magnitudo (w 2,0, cutoff 0,5) + LPIPS-VGG (w 2,0), tanpa GAN; 10.000 iterasi, crop 256, batch efektif 4, AdamW lr 1e-4, bf16; checkpoint dipilih menurut LPIPS validasi |
| Tag checkpoint | `fga_partial_v2.1m40`, `fga_full_v2.1m40` |
| Langkah sampling | 1 (timestep 200) |
| `gain` FGA | 1,0 |

### Set uji

| Set | Jumlah | Degradasi | GT | Color fix | Peran |
|---|---|---|---|---|---|
| ImageNet-Test | 3.000 | sintetis (protokol InvSR), LR 128 → HR 512 | ada | wavelet | tolok ukur utama, distribusi mirip data latih |
| RealSR-V3 | 100 (50 Canon, 50 Nikon) | kamera nyata, ×4 | ada | wavelet | **generalisasi ke degradasi nyata** |
| RealSet80 | 80 | nyata, beragam | tidak ada | tidak ada | kualitas persepsi pada data liar |

Setelan color fix mengikuti protokol paper InvSR dan diterapkan **sama** pada
baseline dan FGA, sehingga selisihnya hanya mengukur FGA. LR yang lebih besar
dari 128 piksel diproses per patch 128 dengan stride 64 (bawaan InvSR).

RealSR-V3 disiapkan dengan `scripts/prepare_realsr.py` dari folder `Test/4`.
Nama berkas LR dan HR disamakan; LR V3 sudah berukuran ¼ HR, sehingga dipakai
apa adanya.

### Metrik

| Kelompok | Metrik |
|---|---|
| Referensi (butuh GT) | PSNR, SSIM, LPIPS-VGG, LPIPS-ALEX, FRC-AUC, FRC pita rendah/menengah/tinggi |
| Tanpa referensi | CLIPIQA, MUSIQ, MANIQA (RealSet80) |

### Uji statistik

Dihitung oleh `scripts/stat_tests.py` dari metrik **per gambar**. Setiap kondisi
dibandingkan dengan baseline pada daftar gambar yang identik.

| | |
|---|---|
| Uji utama | Wilcoxon signed-rank, dua sisi (uji-t berpasangan dilaporkan sebagai pembanding) |
| Koreksi ganda | Benjamini-Hochberg (vonis) dan Bonferroni (dilaporkan), atas seluruh uji dalam satu set |
| Interval kepercayaan | 95%, distribusi-t dan bootstrap persentil (10.000 resample) |
| Ukuran efek | Cohen's dz (≈ 0,2 kecil, 0,5 sedang, 0,8 besar) dan win rate |

Laporan lengkap per set: `out/stat_ImageNet-Test.md`, `out/stat_RealSR-V3.md`,
`out/stat_RealSet80.md`.

---

## Hasil lengkap

Format sel: nilai rata-rata · Δ% terhadap baseline. Kolom terakhir tiap mode
berisi dz dan win rate.

### ImageNet-Test (n = 3.000)

| Metrik | Baseline | partial | dz · win | full | dz · win |
|---|---:|---:|---|---:|---|
| PSNR ↑ | 24,14 | 25,40 · +5,2% | 1,95 · 99% | **25,45** · +5,4% | 1,70 · 97% |
| SSIM ↑ | 0,6789 | 0,7083 · +4,3% | 1,50 · 96% | **0,7127** · +5,0% | 1,50 · 97% |
| LPIPS-VGG ↓ | 0,3422 | 0,3273 · −4,3% | −1,26 · 93% | **0,3233** · −5,5% | −1,39 · 93% |
| LPIPS-ALEX ↓ | 0,2518 | **0,2383** · −5,4% | −0,64 · 75% | 0,2404 · −4,5% | −0,41 · 69% |
| FRC-AUC ↑ | 0,3749 | 0,3932 · +4,9% | 0,87 · 86% | **0,3946** · +5,3% | 0,89 · 88% |
| FRC rendah ↑ | 0,7518 | 0,7629 · +1,5% | 1,20 · 92% | **0,7701** · +2,4% | 1,62 · 98% |
| FRC menengah ↑ | 0,1869 | 0,2125 · +13,7% | 1,02 · 89% | **0,2190** · +17,2% | 1,04 · 89% |
| FRC tinggi ↑ | 0,1881 | **0,2064** · +9,7% | 0,44 · 71% | 0,1970 · +4,7% | 0,19 · 63% |
| CLIPIQA ↑ | **0,7094** | 0,6434 · −9,3% | −1,08 · 11% | 0,6598 · −7,0% | −0,71 · 21% |
| MUSIQ ↑ | 72,29 | **72,39** · +0,1% | 0,06 · 56% | 71,44 · −1,2% | −0,44 · 30% |

Semua selisih signifikan (q-BH < 0,0001). Dengan n = 3.000, efek yang sangat
kecil pun lolos uji. Contohnya MUSIQ `partial` (+0,1%, dz 0,06), yang signifikan
secara statistik tetapi tidak bermakna secara praktis. **Bacalah dz dan Δ, bukan
p.**

### RealSR-V3 (n = 100)

| Metrik | Baseline | partial | dz · win | full | dz · win |
|---|---:|---:|---|---:|---|
| PSNR ↑ | 22,61 | **23,10** · +2,2% | 1,46 · 97% | 22,82 · +1,0% | 0,63 · 79% |
| SSIM ↑ | 0,7114 | **0,7306** · +2,7% | 1,59 · 97% | 0,7291 · +2,5% | 1,42 · 94% |
| LPIPS-VGG ↓ | 0,4056 | 0,3931 · −3,1% | −1,35 · 94% | **0,3912** · −3,5% | −1,40 · 94% |
| LPIPS-ALEX ↓ | 0,3067 | **0,3010** · −1,9% | −0,38 · 69% | 0,3063 · −0,2% ≈ | −0,03 · 52% |
| FRC-AUC ↑ | 0,3717 | 0,3843 · +3,4% | 1,12 · 89% | **0,3854** · +3,7% | 1,03 · 86% |
| FRC rendah ↑ | 0,7572 | 0,7636 · +0,9% | 1,16 · 89% | **0,7679** · +1,4% | 1,46 · 94% |
| FRC menengah ↑ | 0,2151 | 0,2321 · +7,9% | 1,31 · 87% | **0,2372** · +10,3% | 1,35 · 92% |
| FRC tinggi ↑ | 0,1449 | **0,1590** · +9,7% | 0,61 · 81% | 0,1529 · +5,5% | 0,28 · 73% |
| CLIPIQA ↑ | **0,6885** | 0,6538 · −5,0% | −1,01 · 13% | 0,6631 · −3,7% | −0,54 · 29% |
| MUSIQ ↑ | 68,03 | **69,49** · +2,1% | 0,49 · 80% | 68,92 · +1,3% | 0,27 · 62% |

Semua selisih signifikan kecuali LPIPS-ALEX `full` (≈, q-BH 0,45). MUSIQ
`full` signifikan menurut BH (q 0,009) tetapi **tidak** menurut Bonferroni
(p 0,18), jadi buktinya lemah.

### RealSet80 (n = 80, tanpa GT)

| Metrik | Baseline | partial | dz · win | full | dz · win |
|---|---:|---:|---|---:|---|
| CLIPIQA ↑ | **0,7271** | 0,6879 · −5,4% ✗ | −0,98 · 12% | 0,7055 · −3,0% ✗ | −0,50 · 29% |
| MUSIQ ↑ | 69,80 | **69,91** · +0,2% ≈ | 0,07 · 57% | 69,43 · −0,5% ✗¹ | −0,21 · 35% |
| MANIQA ↑ | **0,4656** | 0,4443 · −4,6% ✗ | −0,56 · 28% | 0,4580 · −1,6% ≈ | −0,16 · 36% |

¹ Signifikan menurut BH (q 0,032) tetapi tidak menurut Bonferroni (p 0,13);
efeknya kecil (dz −0,21).

---

## Pembahasan

### Generalisasi ke degradasi nyata

FGA dilatih hanya pada degradasi sintetis Real-ESRGAN. Pada RealSR-V3, yang
berisi pasangan foto kamera nyata, seluruh metrik referensi tetap membaik dengan
efek besar dan win rate 79–97% untuk PSNR, SSIM, dan LPIPS-VGG. Jadi perbaikan
fidelitas **tidak terbatas pada distribusi data latih**. Besarnya memang lebih
kecil daripada di ImageNet-Test (PSNR +0,49 vs +1,26 dB untuk `partial`), sesuai
harapan untuk data di luar distribusi.

### Pita frekuensi

FGA paling kuat menaikkan pita **menengah** (+8% sampai +17%) dan **tinggi**
(+5% sampai +10%). Pita rendah hanya naik 1–2%. Pola yang sama muncul di kedua
set ber-GT, dan ini sesuai rancangan modul: FGA memperbaiki detail halus yang
hilang di upsampling decoder, bukan struktur global citra.

### Trade-off distorsi–persepsi

CLIPIQA turun di **semua** set dan kedua mode, dengan win rate hanya 11–29%.
Sebaliknya, LPIPS (jarak persepsi ke GT) membaik. Artinya keluaran FGA lebih mirip
ground truth, tetapi dinilai kurang "tajam" oleh metrik tanpa-referensi yang
cenderung menyukai tekstur generatif meskipun tidak setia ke GT. Arah ini konsisten
dengan temuan pada evaluasi held-out dan dengan eksperimen `gain` (lihat
Lampiran): semakin besar kontribusi FGA, PSNR naik dan CLIPIQA turun.

Pada RealSet80, yang tidak punya GT, keuntungan fidelitas tidak bisa diukur.
Akibatnya hanya sisi biaya dari trade-off ini yang terlihat. **Belum ada bukti
bahwa FGA meningkatkan kualitas persepsi pada data liar.**

### `partial` vs `full`

| | partial unggul | full unggul |
|---|---|---|
| ImageNet-Test | LPIPS-ALEX, FRC tinggi, MUSIQ | PSNR, SSIM, LPIPS-VGG, FRC-AUC, FRC rendah/menengah, CLIPIQA (turun lebih sedikit) |
| RealSR-V3 | PSNR, SSIM, LPIPS-ALEX, FRC tinggi, MUSIQ | LPIPS-VGG, FRC-AUC, FRC rendah/menengah, CLIPIQA (turun lebih sedikit) |
| RealSet80 | MUSIQ | CLIPIQA, MANIQA (turun lebih sedikit) |

Tidak ada pemenang mutlak:
- **`partial`** paling kuat pada pita tinggi, tujuan utama FGA, dan lebih baik
  pada data nyata RealSR-V3 (PSNR +0,49 vs +0,22 dB).
- **`full`** sedikit lebih baik pada pita rendah-menengah dan merusak CLIPIQA
  lebih sedikit, tetapi memakai sekitar 3× parameter FGA dan memori GPU jauh
  lebih besar. Pada LR > 128 piksel, `full` butuh GPU 48 GB, sedangkan `partial`
  cukup 24 GB.

Dengan biaya lebih rendah dan generalisasi yang lebih baik, **`partial` adalah
konfigurasi yang disarankan**.

---

## Batasan

**Hanya satu rezim sampling.** Seluruh hasil pada `num_steps = 1`. Matriks
eksperimen naskah menuntut 1, 3, dan 5 langkah.

**Overhead komputasi belum diukur secara empiris.** Analisis asimtotik ada di
[`COMPLEXITY.md`](COMPLEXITY.md), tetapi GFLOPs, latensi per citra, dan puncak
memori GPU antar-varian belum diukur.

**Kualitas persepsi tanpa referensi turun.** CLIPIQA konsisten memburuk, dan pada
RealSet80 tidak ada metrik yang membaik. Perlu dikonfirmasi dengan perbandingan
visual, dan bila memungkinkan dengan studi pengguna.

**Satu seed training.** Setiap mode dilatih sekali. Variasi antar-seed training
belum diukur, sehingga uji statistik di atas mencakup variasi antar-citra tetapi
bukan antar-run training.

**Korelasi antar-metrik.** PSNR/SSIM dan FRC-AUC/pita-pitanya saling berkorelasi,
sehingga koreksi ganda di sini konservatif.

---

## Lampiran: evaluasi held-out model v2.1 (data 10k)

Hasil sebelum evaluasi eksternal, dari model `v2.1` yang dilatih pada 5.000 LSDIR +
5.000 FFHQ × 4 undian degradasi. Evaluasinya memakai 40 citra held-out (20 scene,
2 undian) dari distribusi yang sama, **tanpa uji statistik**. Dipertahankan
karena memuat eksperimen `gain`, yang tidak diulang pada set eksternal.

### gain 1.0 — perilaku terlatih

Acuan `baseline_onmix` = InvSR tanpa FGA, 40 citra.

| metrik | baseline | partial | | full | |
|---|---|---|---|---|---|
| PSNR ↑ | 26,45 | 27,04 · +2,2% | **baik** | **27,05** · +2,3% | **baik** |
| SSIM ↑ | 0,7575 | 0,7850 · +3,6% | **baik** | **0,7859** · +3,7% | **baik** |
| LPIPS-VGG ↓ | 0,3400 | 0,3216 · −5,4% | **baik** | **0,3136** · −7,8% | **baik** |
| LPIPS-ALEX ↓ | 0,2072 | 0,2054 · −0,9% | **baik** | **0,2022** · −2,4% | **baik** |
| FRC-AUC ↑ | 0,4371 | **0,4870** · +11,4% | **baik** | 0,4836 · +10,6% | **baik** |
| FRC tinggi ↑ | 0,3829 | **0,4593** · +20,0% | **baik** | 0,4473 · +16,8% | **baik** |
| CLIPIQA ↑ | **0,6686** | 0,5598 · −16,3% | buruk | 0,5789 · −13,4% | buruk |
| MUSIQ ↑ | **73,31** | 70,77 · −3,5% | buruk | 72,44 · −1,2% | buruk |

### Trade-off terhadap `gain`

`gain` adalah pengali cabang residual FGA saat inferensi:
`output = base + gain × delta`. Nilai 0 melewati FGA sepenuhnya dan menghasilkan
baseline persis; nilai negatif membalik koreksi menjadi unsharp mask.

| gain | PSNR | SSIM | LPIPS-VGG | FRC-AUC | FRC tinggi | CLIPIQA |
|---|---|---|---|---|---|---|
| −0,5 (partial) | 25,83 | 0,7331 | 0,3579 | 0,4081 | 0,3403 | **0,6907** |
| −0,5 (full) | 26,07 | 0,7381 | 0,3628 | 0,4207 | 0,3735 | 0,6832 |
| **0 (baseline)** | 26,45 | 0,7575 | 0,3400 | 0,4371 | 0,3829 | 0,6686 |
| 1,0 (partial) | 27,04 | 0,7850 | 0,3216 | **0,4870** | **0,4593** | 0,5598 |
| 1,0 (full) | **27,05** | **0,7859** | **0,3136** | 0,4836 | 0,4473 | 0,5789 |

Seluruh metrik bergerak **monoton** terhadap gain. PSNR, SSIM, LPIPS-VGG, dan FRC
membaik seiring gain naik, sedangkan CLIPIQA turun. Karena `gain` parameter
inferensi, seluruh kurva dihasilkan dari satu checkpoint tanpa pelatihan ulang.
Ini memberi kendali pasca-training atas posisi di kurva trade-off distorsi–
persepsi.

### Metrik FRC

Fourier Ring Correlation mengukur korelasi antara hasil SR dan ground truth
**secara terpisah untuk tiap cincin frekuensi**, lalu memberi bobot sama pada
tiap cincin:

```
FRC(q) = Re[ Σ F_sr · conj(F_gt) ] / sqrt( Σ|F_sr|² · Σ|F_gt|² )
```

PSNR dan SSIM didominasi komponen frekuensi rendah, karena spektrum citra natural
meluruh kira-kira 1/f. Kesalahan pada detail halus nyaris tidak memengaruhi
keduanya. FRC tidak punya bias itu.

| pita | rentang | ukuran fitur |
|---|---|---|
| rendah | 0–33% Nyquist | > 6 piksel — bentuk besar, gradien |
| menengah | 33–67% | 3–6 piksel — tekstur sedang |
| **tinggi** | 67–100% | 2–3 piksel — **detail terhalus** |
