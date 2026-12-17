# Hasil Evaluasi InvSR + FGA

Dokumen ini memuat hasil utama penelitian, yaitu integrasi Fourier-Guided Attention
(FGA) pada decoder VAE InvSR. Hasil itu dievaluasi pada tiga set uji eksternal sesuai
protokol InvSR (ImageNet-Test, RealSR-V3, RealSet80) dan diuji dengan uji statistik
berpasangan.

Dokumen pendamping: [`TRAINING.md`](TRAINING.md) (desain dan alasan tiap komponen
loss), [`COMPLEXITY.md`](COMPLEXITY.md) (analisis kompleksitas),
[`MODAL.md`](MODAL.md) (cara menjalankan ulang), dan [`PLAN_BAB3.md`](PLAN_BAB3.md)
(pemetaan hasil ke subbab Bab III). Seluruh grafik dan tabel turunan ada di
`out/figures/` dan dibuat ulang oleh `scripts/make_figures.py` serta
`scripts/make_panels.py`.

---

## Ringkasan

Tabel 1 memuat selisih model `v2.1m40` terhadap baseline InvSR pada 1 langkah
sampling. Model itu dilatih pada 20.000 citra LSDIR dan 20.000 citra FFHQ. Tanda ✓
berarti signifikan lebih baik, ✗ berarti signifikan lebih buruk, dan ≈ berarti tidak
berbeda nyata (Wilcoxon, q-BH < 0,05).

**Tabel 1.** Ringkasan selisih terhadap baseline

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

Dari Tabel 1 dapat ditarik kesimpulan berikut:

1. **Fidelitas rekonstruksi naik secara konsisten dan signifikan**, termasuk pada
   foto kamera nyata (RealSR-V3) yang degradasinya tidak pernah dilihat model saat
   training. Perbaikan itu muncul di semua metrik referensi dengan efek yang besar
   (|dz| umumnya 0,6 sampai 1,9).
2. **Pita frekuensi tinggi, yang menjadi sasaran rancangan FGA, membaik secara
   signifikan** pada kedua set yang memiliki GT. Kenaikan terbesar diberikan oleh
   konfigurasi `partial` (+9,7%).
3. **Sebagai gantinya, CLIPIQA turun di semua set dan pada kedua mode**, sedangkan
   metrik tanpa referensi yang lain tidak konsisten arahnya. Pola ini sesuai dengan
   trade-off distorsi-persepsi: keluaran FGA lebih
   setia pada ground truth, tetapi dinilai kurang "generatif" oleh CLIPIQA.
4. **Komponen LPIPS dalam loss diperlukan.** Tanpa LPIPS, PSNR dan FRC naik lebih
   jauh lagi, tetapi LPIPS justru memburuk secara signifikan di kedua set ber-GT
   (bagian [Ablasi LPIPS](#ablasi-lpips)).
5. **Kontribusi FGA dapat diatur setelah training.** Pada RealSR-V3, PSNR, SSIM,
   dan FRC naik monoton terhadap `gain`, sedangkan LPIPS terbaik dicapai di sekitar
   `gain` 1,0 (bagian [Sweep `gain`](#sweep-gain-pada-realsr-v3)).
6. **Biaya komputasinya sedang.** Pada L40S, `partial` menambah 5,7% GFLOPs decoder
   dan 23 sampai 27% waktu per citra, tetapi memori puncak pada LR 250×350 naik dari
   6,8 GB menjadi 19,2 GB (bagian [Overhead](#overhead-komputasi)).
7. **FGA bukan perbaikan decoder secara umum.** Pada round-trip VAE citra bersih
   DIV2K, semua varian menurunkan PSNR. Modul ini belajar mengoreksi galat yang
   khas pada latent keluaran InvSR (bagian [Round-trip VAE](#round-trip-vae-div2k)).
8. **Baseline mereproduksi paper InvSR** pada ImageNet-Test dan RealSet80 sampai
   digit terakhir yang dicetak. Pada RealSR-V3, metrik berreferensi baseline lebih
   rendah daripada paper (bagian [Reproduksi baseline](#reproduksi-baseline)).
9. **Perbaikan frekuensi tinggi hanya berlaku pada 1 langkah.** Pada sampling 3 dan
   5 langkah, PSNR, SSIM, dan LPIPS tetap membaik signifikan (ΔPSNR sampai +1,94 dB),
   tetapi FRC pita tinggi dan FRC-64 TOP25 berbalik lebih buruk daripada baseline
   (bagian [Sampling 3 dan 5 langkah](#sampling-3-dan-5-langkah)).
10. **Vonis tahan seed, besar efek TOP25 tidak.** Run ulang dengan seed 2026 memberi
   vonis yang sama untuk PSNR, SSIM, LPIPS, FRC pita tinggi, dan CLIPIQA di kedua set
   ber-GT. FRC-64 TOP25 `partial` tetap positif, tetapi turun dari +4,2% ke +0,9% pada
   ImageNet-Test (bagian [Variasi antar-seed](#variasi-antar-seed)).

---

## Protokol evaluasi

### Model

| | |
|---|---|
| Backbone | SD-Turbo + noise predictor InvSR (`noise_predictor_sd_turbo_v5.pth`), **seluruhnya dibekukan** |
| Modul dilatih | FGA saja, di decoder VAE (`partial`: upsampler terakhir, 595.876 parameter; `full`: ketiga upsampler, 2.377.964 parameter) |
| Checkpoint | `*_best.pth` menurut LPIPS validasi: `partial` step 8.500, `full` step 10.000 |
| Data latih | 20.000 LSDIR + 20.000 FFHQ (tag `mix40k`), 1 undian degradasi Real-ESRGAN per citra |
| Konfigurasi latih | resep v2.1 (terverifikasi dari `config.json`, lihat `TRAINING.md` §6.4): L1 (w 0,1) + loss frekuensi magnitudo (w 2,0, cutoff 0,5) + LPIPS-VGG (w 2,0), tanpa GAN; 10.000 iterasi, crop 256, batch efektif 4, AdamW lr 1e-4, bf16; checkpoint dipilih menurut LPIPS validasi |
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
baseline maupun FGA, sehingga selisih yang terukur hanya berasal dari FGA. Citra LR
yang lebih besar dari 128 piksel diproses per patch 128 dengan stride 64, sesuai
bawaan InvSR.

RealSR-V3 disiapkan dengan `scripts/prepare_realsr.py` dari folder `Test/4`, dan nama
berkas LR serta HR disamakan. Karena LR pada V3 sudah berukuran ¼ HR, citra itu
dipakai apa adanya tanpa diperkecil lagi.

### Metrik

| Kelompok | Metrik |
|---|---|
| Referensi (butuh GT) | PSNR, SSIM, LPIPS-VGG, LPIPS-ALEX, FRC-AUC, FRC pita rendah/menengah/tinggi, FRC-64 AUC dan TOP25 |
| Tanpa referensi | CLIPIQA, MUSIQ, MANIQA (RealSet80) |

Ada dua varian FRC. **FRC pita** memakai satu cincin per piksel jari-jari, lalu
dirata-rata per sepertiga rentang frekuensi (lihat [Metrik FRC](#metrik-frc)).
**FRC-64** mengikuti protokol proposal (Bab II 2.6): spektrum dibagi menjadi 64
cincin yang masing-masing berisi jumlah titik frekuensi yang kurang lebih sama.
FRC64_AUC adalah rerata ke-64 cincin, sedangkan FRC64_TOP25 adalah rerata 16 cincin
terluar. Jumlah titik frekuensi bertambah sebanding dengan jari-jari, sehingga 25%
titik terluar berada di antara sekitar 0,87 dan 1,0 Nyquist. TOP25 dengan demikian
hanya mengukur pita yang sangat dekat dengan Nyquist, lebih sempit daripada FRC pita
tinggi (0,67 sampai 1,0).

### Uji statistik

Uji statistik dihitung oleh `scripts/stat_tests.py` dari metrik **per gambar**, dan
setiap kondisi dibandingkan dengan baseline pada daftar gambar yang identik.

| | |
|---|---|
| Uji utama | Wilcoxon signed-rank, dua sisi (uji-t berpasangan dilaporkan sebagai pembanding) |
| Koreksi ganda | Benjamini-Hochberg (vonis) dan Bonferroni (dilaporkan), atas seluruh uji dalam satu set |
| Interval kepercayaan | 95%, distribusi-t dan bootstrap persentil (10.000 resample) |
| Ukuran efek | Cohen's dz (≈ 0,2 kecil, 0,5 sedang, 0,8 besar) dan win rate |

Laporan lengkap untuk tiap set tersimpan di `out/stat_ImageNet-Test.md`,
`out/stat_RealSR-V3.md`, dan `out/stat_RealSet80.md`.

---

## Hasil lengkap

Setiap sel berisi nilai rata-rata, lalu Δ% terhadap baseline. Kolom di sebelah
kanan tiap mode berisi dz dan win rate (persentase citra yang membaik).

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
| FRC-64 AUC ↑ | 0,2379 | **0,2577** · +8,3% | 0,68 · 79% | 0,2554 · +7,4% | 0,56 · 76% |
| FRC-64 TOP25 ↑ | 0,2217 | **0,2310** · +4,2% | 0,18 · 61% | 0,2185 · −1,5% ≈ | −0,05 · 53% |
| CLIPIQA ↑ | **0,7094** | 0,6434 · −9,3% | −1,08 · 11% | 0,6598 · −7,0% | −0,71 · 21% |
| MUSIQ ↑ | 72,29 | **72,39** · +0,1% | 0,06 · 56% | 71,44 · −1,2% | −0,44 · 30% |

Semua selisih pada ImageNet-Test signifikan (q-BH < 0,0001), kecuali FRC-64 TOP25
`full` (≈, q-BH 0,85). Dengan n = 3.000, efek
yang sangat kecil pun lolos uji, misalnya MUSIQ `partial` (+0,1%, dz 0,06) yang
signifikan secara statistik tetapi tidak bermakna secara praktis. Karena itu, besar
perubahan pada set ini dibaca dari dz dan Δ, sedangkan nilai p hanya menunjukkan
bahwa arahnya tidak kebetulan.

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
| FRC-64 AUC ↑ | 0,2244 | **0,2386** · +6,3% | 0,89 · 86% | 0,2371 · +5,6% | 0,67 · 82% |
| FRC-64 TOP25 ↑ | 0,1609 | **0,1708** · +6,1% | 0,30 · 74% | 0,1592 · −1,1% ≈ | −0,04 · 59% |
| CLIPIQA ↑ | **0,6885** | 0,6538 · −5,0% | −1,01 · 13% | 0,6631 · −3,7% | −0,54 · 29% |
| MUSIQ ↑ | 68,03 | **69,49** · +2,1% | 0,49 · 80% | 68,92 · +1,3% | 0,27 · 62% |

Semua selisih pada RealSR-V3 signifikan kecuali LPIPS-ALEX `full` (≈, q-BH 0,45) dan
FRC-64 TOP25 `full` (≈, q-BH 0,18).
MUSIQ `full` signifikan menurut BH (q 0,009) tetapi **tidak** menurut Bonferroni
(p 0,18), sehingga bukti untuk metrik itu lemah.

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

FGA hanya dilatih pada degradasi sintetis Real-ESRGAN, tetapi pada RealSR-V3, yang
berisi pasangan foto kamera nyata, seluruh metrik referensi tetap membaik. Efeknya
besar, dengan win rate 79 sampai 97% untuk PSNR, SSIM, dan LPIPS-VGG, sehingga
perbaikan fidelitas **tidak terbatas pada distribusi data latih**. Besarnya memang
lebih kecil daripada di ImageNet-Test (PSNR +0,49 dB lawan +1,26 dB untuk `partial`),
dan penurunan ini wajar untuk data di luar distribusi training.

### Pita frekuensi

Kenaikan terbesar terjadi pada pita **menengah** (+8% sampai +17%) dan **tinggi**
(+5% sampai +10%), sedangkan pita rendah hanya naik 1 sampai 2%. Pola yang sama
muncul di kedua set yang memiliki GT, dan pola itu sesuai dengan rancangan modul:
FGA ditujukan untuk memulihkan detail halus yang hilang saat upsampling di dalam
decoder, sementara struktur global citra sudah dibawa oleh jalur bawaan.

Kurva FRC rata-rata (`out/figures/frc_ImageNet-Test.png`, `frc_RealSR-V3.png`)
memperlihatkan bentuk kenaikan itu lebih rinci. Selisih terhadap baseline tumbuh
perlahan dari frekuensi rendah, memuncak di pita menengah (0,35 sampai 0,6), lalu
mengecil menuju Nyquist. `partial` paling stabil di ujung atas dan tetap di atas
baseline sampai f ≈ 1. `full` turun ke bawah baseline di f > 0,9 pada ImageNet-Test,
dan inilah sebabnya FRC-64 TOP25 `full` tidak berbeda nyata dari baseline.

Kurva `full` juga memiliki takik sempit, terutama di f ≈ 0,25, 0,5, dan 0,75
Nyquist, ditambah satu takik di 0,35 yang tidak sesuai pola itu. Ketiga posisi utama
adalah harmonik periode 8 piksel, sama dengan faktor turun-sampel latent VAE, dan
takik muncul pada ImageNet-Test, RealSR-V3, maupun round-trip DIV2K.
`partial` tidak memiliki takik ini. Dugaan kami, FGA pada upsampler awal menyisipkan
pola berkala sejajar grid latent. Dugaan ini belum diuji langsung, misalnya dengan
spektrum selisih `full` − baseline.

### Trade-off distorsi-persepsi

CLIPIQA turun di **semua** set dan pada kedua mode, dengan win rate hanya 11 sampai
29%. Sebaliknya, LPIPS, yang mengukur jarak persepsi terhadap GT, justru membaik.
Keluaran FGA dengan demikian lebih mirip ground truth, tetapi dinilai kurang
"tajam" oleh metrik tanpa referensi yang cenderung menyukai tekstur generatif
walaupun tekstur itu tidak setia pada GT. Arah ini konsisten dengan temuan pada
evaluasi held-out dan dengan [sweep `gain`](#sweep-gain-pada-realsr-v3), karena PSNR
naik dan CLIPIQA turun seiring kontribusi FGA diperbesar.

Pada RealSet80, yang tidak memiliki GT, keuntungan fidelitas tidak dapat diukur,
sehingga hanya sisi biaya dari trade-off ini yang terlihat. **Belum ada bukti bahwa
FGA meningkatkan kualitas persepsi pada citra dunia nyata tanpa GT.**

### `partial` vs `full`

| | partial unggul | full unggul |
|---|---|---|
| ImageNet-Test | LPIPS-ALEX, FRC tinggi, MUSIQ | PSNR, SSIM, LPIPS-VGG, FRC-AUC, FRC rendah/menengah, CLIPIQA (turun lebih sedikit) |
| RealSR-V3 | PSNR, SSIM, LPIPS-ALEX, FRC tinggi, MUSIQ | LPIPS-VGG, FRC-AUC, FRC rendah/menengah, CLIPIQA (turun lebih sedikit) |
| RealSet80 | MUSIQ | CLIPIQA, MANIQA (turun lebih sedikit) |

Kedua mode unggul pada metrik yang berbeda, dan tidak ada yang unggul di semuanya.

- **`partial`** paling kuat pada pita tinggi, yang menjadi tujuan utama FGA, dan
  lebih baik pada data nyata RealSR-V3 (PSNR +0,49 dB lawan +0,22 dB).
- **`full`** sedikit lebih baik pada pita rendah dan menengah, serta menurunkan
  CLIPIQA lebih sedikit. Namun, mode ini memakai sekitar 4× parameter FGA
  (2.377.964 lawan 595.876), lebih lambat (+37,8% lawan +26,7% per citra RealSR),
  tidak memperbaiki pita terdekat Nyquist (FRC-64 TOP25 ≈), dan meninggalkan takik
  periode 8 piksel pada kurva FRC. Dalam praktik, inferensi `full` pada RealSR-V3
  dan RealSet80 gagal di L4 24 GB sehingga dijalankan di L40S 48 GB. Pengukuran
  memori puncak satu citra (bagian [Overhead](#overhead-komputasi)) memberi angka
  yang hampir sama untuk kedua mode, jadi kegagalan itu belum dapat dijelaskan dari
  memori puncak saja.

Karena biayanya lebih rendah, generalisasinya lebih baik, dan kurvanya bebas takik,
**`partial` disarankan sebagai konfigurasi utama**.

---

## Reproduksi baseline

Baseline dibandingkan dengan Tabel 2 dan 3 paper InvSR (arXiv 2412.09013v2, baris
"InvSR-1 (Ours)"). Rincian ada di `out/figures/baseline_vs_paper.md`.

| Set | Metrik | Paper | Kita | Selisih |
|---|---|---|---|---|
| ImageNet-Test | PSNR / SSIM | 24,14 / 0,6789 | 24,14 / 0,6789 | 0 / 0 |
| | LPIPS | 0,2517 | 0,2518 (ALEX) | +0,0001 |
| | CLIPIQA / MUSIQ | 0,7093 / 72,29 | 0,7094 / 72,29 | +0,0001 / +0,002 |
| RealSR-V3 | PSNR / SSIM | 24,50 / 0,7262 | 22,61 / 0,7114 | −1,89 / −0,015 |
| | LPIPS | 0,2872 | 0,3067 (ALEX) | +0,0195 |
| | CLIPIQA / MUSIQ | 0,6918 / 67,46 | 0,6885 / 68,03 | −0,003 / +0,58 |
| RealSet80 | CLIPIQA / MUSIQ | 0,7291 / 69,81 | 0,7271 / 69,80 | −0,002 / −0,007 |

ImageNet-Test dan RealSet80 tereproduksi tepat. LPIPS paper cocok dengan backbone
AlexNet, walaupun paper tidak menyebutkannya. Pada RealSR-V3, metrik tanpa referensi
dekat dengan paper, tetapi metrik berreferensi lebih rendah. Sumber data (RealSR V3
dari `csjcai/RealSR`, sesuai README InvSR), setelan inferensi (default repo publik),
dan alignment GT (geser ±6 piksel hanya menambah 0,03 dB) sudah diperiksa. Satu-satunya
perbedaan yang tersisa antarset adalah chopping: LR RealSR dipecah menjadi patch 128,
sedangkan LR ImageNet-Test diproses utuh. Penyebab selisih ini belum diketahui.

Selisih tersebut tidak memengaruhi perbandingan FGA, karena baseline dan FGA
dijalankan dengan pipeline, data, dan metrik yang identik.

---

## Ablasi LPIPS

Untuk menguji peran komponen LPIPS-VGG dalam loss, kedua mode dilatih ulang dengan
`--w-lpips 0` dan checkpoint dipilih menurut loss total (tag `v2.1m40nolp`). Komponen
lain sama dengan `v2.1m40`.

**ImageNet-Test (n = 3.000)**, Δ% terhadap baseline, q-BH < 0,0001 kecuali ditandai

| Metrik | partial | partial nolp | full | full nolp |
|---|---|---|---|---|
| PSNR ↑ | +1,26 dB | **+1,79 dB** | +1,31 dB | **+2,10 dB** |
| SSIM ↑ | +4,3% | +4,9% | +5,0% | **+5,9%** |
| LPIPS-VGG ↓ | **−4,3%** | +3,5% ✗ | **−5,5%** | +8,9% ✗ |
| LPIPS-ALEX ↓ | **−5,4%** | +3,9% ✗ | −4,5% | +26,3% ✗ |
| FRC tinggi ↑ | +9,7% | **+13,3%** | +4,7% | +8,7% |
| FRC-64 TOP25 ↑ | +4,2% | **+10,9%** | −1,5% ≈ | +3,6% |
| CLIPIQA ↑ | −9,3% | −8,7% | −7,0% | −15,9% |
| MUSIQ ↑ | +0,1% | −0,9% | −1,2% | −2,9% |

**RealSR-V3 (n = 100)**

| Metrik | partial | partial nolp | full | full nolp |
|---|---|---|---|---|
| PSNR ↑ | +0,49 dB | **+0,79 dB** | +0,22 dB | +0,78 dB |
| SSIM ↑ | +2,7% | +2,9% | +2,5% | **+3,9%** |
| LPIPS-VGG ↓ | −3,1% | +4,4% ✗ | **−3,5%** | +6,2% ✗ |
| LPIPS-ALEX ↓ | **−1,9%** | +6,3% ✗ | −0,2% ≈ | +17,3% ✗ |
| FRC tinggi ↑ | **+9,7%** | +8,7% | +5,5% | +8,6% |
| FRC-64 TOP25 ↑ | **+6,1%** | +6,1% | −1,1% ≈ | +1,3%¹ |
| CLIPIQA ↑ | −5,0% | −4,8% | −3,7% | −10,4% |
| MUSIQ ↑ | **+2,1%** | +1,5% ≈ | +1,3% | −0,7% ≈ |

¹ Signifikan menurut BH (q 0,045), tidak menurut Bonferroni.

Pada RealSet80, varian nolp menurunkan CLIPIQA dan MUSIQ (`partial` nolp −5,6% dan
−1,2%, `full` nolp −10,9% dan −3,8%, semuanya signifikan), sedangkan MANIQA `full`
nolp tidak berubah (≈).

Tanpa LPIPS, FGA mengejar fidelitas piksel: PSNR, SSIM, dan FRC naik lebih jauh,
tetapi jarak persepsi terhadap GT memburuk, dengan win rate LPIPS-VGG hanya 3 sampai
22%. Kerugian ini paling besar pada `full` nolp (LPIPS-ALEX +26% di ImageNet-Test).
Komponen LPIPS dengan demikian yang membuat perbaikan fidelitas `v2.1m40` tidak
dibayar dengan keluaran yang lebih kabur. Kurva FRC (`out/figures/frc_*.png`) juga
menunjukkan bahwa varian nolp memberi kenaikan terbesar di pita menengah, sekitar
0,4 Nyquist, yang konsisten dengan keluaran yang lebih halus tetapi lebih setia.

---

## Sweep `gain` pada RealSR-V3

`gain` mengalikan cabang residual FGA saat inferensi (`output = base + gain × delta`),
sehingga satu checkpoint `partial` `v2.1m40` dapat dievaluasi pada beberapa tingkat
kontribusi tanpa training ulang. `gain` 0 identik dengan baseline. Laporan lengkap:
`out/stat_RealSR-V3_gain.md`; grafik: `out/figures/gain_RealSR-V3.png`.

| gain | PSNR | SSIM | LPIPS-VGG | LPIPS-ALEX | FRC tinggi | FRC-64 TOP25 | CLIPIQA | MUSIQ |
|---|---|---|---|---|---|---|---|---|
| −0,5 | 22,29 | 0,6979 | 0,4173 | 0,3115 | 0,1424 | 0,1600 ≈ | 0,6699 | 67,24 |
| **0 (baseline)** | 22,61 | 0,7114 | 0,4056 | 0,3067 | 0,1449 | 0,1609 | **0,6885** | 68,03 |
| 0,5 | 22,90 | 0,7229 | 0,3965 | 0,3029 | 0,1504 | 0,1637 | 0,6728 | 69,07 |
| 1,0 | 23,10 | 0,7306 | **0,3931** | **0,3010** | 0,1590 | 0,1708 | 0,6538 | **69,49** |
| 1,5 | **23,19** | **0,7336** | 0,3978 | 0,3030¹ | **0,1669** | **0,1782** | 0,6416 | 69,15 |

¹ Signifikan menurut BH (q 0,049), tidak menurut Bonferroni.

PSNR, SSIM, dan FRC naik monoton dari `gain` −0,5 sampai 1,5, dan CLIPIQA turun
monoton dari 0 ke atas. Kedua LPIPS dan MUSIQ mencapai nilai terbaik di `gain` 1,0,
lalu memburuk lagi di 1,5. Jadi titik latih (`gain` 1,0) adalah optimum persepsi, dan
menaikkan `gain` lebih jauh hanya menambah fidelitas piksel serta frekuensi tinggi
dengan biaya persepsi. `gain` −0,5 memperburuk semua metrik, termasuk CLIPIQA
(−2,7%), sehingga membalik arah koreksi FGA tidak berguna. Pola ini sama dengan sweep pada data held-out di Lampiran.

---

## Sampling 3 dan 5 langkah

Checkpoint `v2.1m40` yang sama (dilatih pada laten 1 langkah) dijalankan dengan
timestep bawaan InvSR: {200, 100, 50} untuk 3 langkah dan {250, 200, 150, 100, 50}
untuk 5 langkah, color fix wavelet, pada ImageNet-Test dan RealSR-V3. Perintah ada di
[`MODAL.md` §10h](MODAL.md); laporan lengkap di `out/stat_<Set>_s3.md` dan
`out/stat_<Set>_s5.md`.

**Cek baseline.** PSNR baseline ImageNet-Test 23,41 dB (3 langkah) dan 22,70 dB
(5 langkah), sama dengan Tabel 1 paper InvSR.

**Rerata absolut** (baseline / partial / full):

| Set | Langkah | PSNR | LPIPS-ALEX | FRC tinggi | FRC-64 TOP25 | CLIPIQA | MUSIQ |
|---|---|---|---|---|---|---|---|
| ImageNet-Test | 1 | 24,14 / 25,40 / 25,45 | 0,252 / 0,238 / 0,240 | 0,188 / 0,206 / 0,197 | 0,222 / 0,231 / 0,219 | 0,709 / 0,643 / 0,660 | 72,29 / 72,39 / 71,44 |
| | 3 | 23,41 / 24,86 / 25,18 | 0,265 / 0,244 / 0,242 | 0,214 / 0,202 / 0,192 | 0,258 / 0,226 / 0,214 | 0,685 / 0,631 / 0,652 | 70,71 / 71,92 / 70,84 |
| | 5 | 22,70 / 24,14 / 24,64 | 0,284 / 0,256 / 0,250 | 0,236 / 0,200 / 0,188 | 0,284 / 0,220 / 0,210 | 0,673 / 0,625 / 0,655 | 69,85 / 71,78 / 71,00 |
| RealSR-V3 | 1 | 22,61 / 23,10 / 22,82 | 0,307 / 0,301 / 0,306 | 0,145 / 0,159 / 0,153 | 0,161 / 0,171 / 0,159 | 0,689 / 0,654 / 0,663 | 68,03 / 69,49 / 68,92 |
| | 3 | 22,22 / 22,82 / 22,67 | 0,307 / 0,301 / 0,307 | 0,150 / 0,154 / 0,147 | 0,174 / 0,168 / 0,154 | 0,669 / 0,642 / 0,663 | 66,81 / 68,68 / 68,54 |
| | 5 | 21,81 / 22,41 / 22,40 | 0,316 / 0,305 / 0,311 | 0,161 / 0,151 / 0,143 | 0,194 / 0,166 / 0,150 | 0,654 / 0,633 / 0,665 | 65,38 / 67,57 / 68,23 |

**Selisih terhadap baseline** (✓/✗ signifikan lebih baik/buruk, ≈ tidak berbeda nyata,
q-BH < 0,05):

| Set | Mode | Langkah | PSNR | SSIM | LPIPS-VGG | LPIPS-ALEX | FRC-AUC | FRC tinggi | FRC-64 TOP25 | CLIPIQA | MUSIQ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ImageNet-Test | partial | 1 | +1,26 dB ✓ | +0,029 ✓ | −4,3% ✓ | −5,4% ✓ | +4,9% ✓ | +9,7% ✓ | +4,2% ✓ | −9,3% ✗ | +0,1% ✓ |
| | | 3 | +1,45 dB ✓ | +0,038 ✓ | −4,3% ✓ | −8,0% ✓ | +2,5% ✓ | −5,5% ✗ | −12,5% ✗ | −7,9% ✗ | +1,7% ✓ |
| | | 5 | +1,45 dB ✓ | +0,043 ✓ | −4,9% ✓ | −10,1% ✓ | +0,2% ✓ | −15,4% ✗ | −22,4% ✗ | −7,2% ✗ | +2,8% ✓ |
| | full | 1 | +1,31 dB ✓ | +0,034 ✓ | −5,5% ✓ | −4,5% ✓ | +5,3% ✓ | +4,7% ✓ | −1,5% ≈ | −7,0% ✗ | −1,2% ✗ |
| | | 3 | +1,77 dB ✓ | +0,049 ✓ | −6,3% ✓ | −8,6% ✓ | +3,4% ✓ | −10,3% ✗ | −17,1% ✗ | −4,9% ✗ | +0,2% ≈ |
| | | 5 | +1,94 dB ✓ | +0,059 ✓ | −7,3% ✓ | −12,0% ✓ | +1,2% ✓ | −20,1% ✗ | −25,9% ✗ | −2,7% ✗ | +1,7% ✓ |
| RealSR-V3 | partial | 1 | +0,49 dB ✓ | +0,019 ✓ | −3,1% ✓ | −1,9% ✓ | +3,4% ✓ | +9,7% ✓ | +6,1% ✓ | −5,0% ✗ | +2,1% ✓ |
| | | 3 | +0,60 dB ✓ | +0,026 ✓ | −3,3% ✓ | −1,9% ✓ | +2,9% ✓ | +3,0% ✓ | −3,5% ≈ | −4,0% ✗ | +2,8% ✓ |
| | | 5 | +0,60 dB ✓ | +0,030 ✓ | −3,8% ✓ | −3,5% ✓ | +1,7% ✓ | −6,1% ≈ | −14,6% ✗ | −3,3% ✗ | +3,3% ✓ |
| | full | 1 | +0,22 dB ✓ | +0,018 ✓ | −3,5% ✓ | −0,2% ≈ | +3,7% ✓ | +5,5% ✓ | −1,1% ≈ | −3,7% ✗ | +1,3% ✓ |
| | | 3 | +0,45 dB ✓ | +0,030 ✓ | −4,2% ✓ | +0,2% ≈ | +3,7% ✓ | −1,6% ≈ | −11,5% ✗ | −0,9% ≈ | +2,6% ✓ |
| | | 5 | +0,59 dB ✓ | +0,040 ✓ | −5,2% ✓ | −1,8% ✓ | +2,7% ✓ | −11,5% ✗ | −22,8% ✗ | +1,6% ≈ | +4,4% ✓ |

Keluarga BH baris 1 langkah mencakup varian `nolp` (m = 48); baris 3 dan 5 langkah
hanya `partial` dan `full` (m = 24).

**Temuan:**

1. **Fidelitas piksel dan LPIPS bertahan, bahkan membesar.** Baseline ImageNet-Test
   kehilangan sekitar 0,7 dB per tambahan langkah, FGA kehilangan lebih sedikit. ΔPSNR
   `full` naik dari +1,31 ke +1,94 dB, ΔLPIPS-ALEX dari −4,5% ke −12,0%.
2. **Frekuensi tinggi berbalik.** FRC tinggi dan FRC-64 TOP25 baseline naik bersama
   jumlah langkah (ImageNet-Test TOP25 0,222 → 0,258 → 0,284), sedangkan FGA tetap di
   kisaran yang sama (`partial` sekitar 0,22). Pada 5 langkah FGA kalah signifikan
   (win rate TOP25 12–15% pada ImageNet-Test).
3. **MUSIQ ikut naik**, dan penurunan CLIPIQA mengecil; pada `full` RealSR-V3 3 dan
   5 langkah CLIPIQA tidak berbeda nyata dari baseline.
4. **Dugaan:** FGA belajar mengoreksi laten 1 langkah dan menarik keluaran ke tingkat
   detail frekuensi tinggi rezim itu. Pada laten multi-langkah yang lebih kaya detail,
   koreksi yang sama meredam sebagian detail yang benar. Belum diuji (misalnya training
   pada laten 3 langkah).

Klaim perbaikan frekuensi tinggi karena itu terbatas pada sampling 1 langkah.

---

## Variasi antar-seed

`partial` dan `full` dilatih ulang dengan `--seed 2026` (tag `v2.1m40seed2`). Config
identik dengan run seed 123456 kecuali `seed` dan `out_dir`; 20 scene validasi sama karena
dipilih dari nama scene. Evaluasi 1 langkah, color fix wavelet, ImageNet-Test dan
RealSR-V3. Perintah di [`MODAL.md` §10i](MODAL.md); laporan di `out/stat_<Set>_seed.md`
(keempat run vs baseline, m = 48) dan `out/stat_<Set>_<mode>_seed2vs1.md` (seed 2 vs
seed 1 berpasangan, m = 12).

**Checkpoint terbaik** (LPIPS validasi):

| Run | Iterasi terbaik | LPIPS val | PSNR val |
|---|---:|---:|---:|
| `partial` seed 1 | 8.500 | 0,2750 | 25,04 |
| `partial` seed 2 | 10.000 | 0,2760 | 25,02 |
| `full` seed 1 | 10.000 | 0,2634 | 25,13 |
| `full` seed 2 | 9.500 | 0,2635 | 25,16 |

**Selisih terhadap baseline** (✓/✗ signifikan lebih baik/buruk, ≈ tidak berbeda nyata,
q-BH < 0,05):

| Set | Mode | Seed | PSNR | SSIM | LPIPS-VGG | LPIPS-ALEX | FRC tinggi | FRC-64 TOP25 | CLIPIQA | MUSIQ |
|---|---|---|---|---|---|---|---|---|---|---|
| ImageNet-Test | partial | 1 | +1,26 dB ✓ | +0,029 ✓ | −4,3% ✓ | −5,4% ✓ | +9,7% ✓ | +4,2% ✓ | −9,3% ✗ | +0,1% ✓ |
| | | 2 | +1,26 dB ✓ | +0,029 ✓ | −4,2% ✓ | −5,3% ✓ | +7,0% ✓ | +0,9% ✓ | −7,9% ✗ | +0,3% ✓ |
| | full | 1 | +1,31 dB ✓ | +0,034 ✓ | −5,5% ✓ | −4,5% ✓ | +4,7% ✓ | −1,5% ≈ | −7,0% ✗ | −1,2% ✗ |
| | | 2 | +1,43 dB ✓ | +0,036 ✓ | −5,6% ✓ | −4,7% ✓ | +6,2% ✓ | −0,1% ✗¹ | −7,7% ✗ | −1,2% ✗ |
| RealSR-V3 | partial | 1 | +0,49 dB ✓ | +0,019 ✓ | −3,1% ✓ | −1,9% ✓ | +9,7% ✓ | +6,1% ✓ | −5,0% ✗ | +2,1% ✓ |
| | | 2 | +0,50 dB ✓ | +0,020 ✓ | −3,0% ✓ | −1,8% ✓ | +8,8% ✓ | +4,9% ✓ | −3,7% ✗ | +1,9% ✓ |
| | full | 1 | +0,22 dB ✓ | +0,018 ✓ | −3,5% ✓ | −0,2% ≈ | +5,5% ✓ | −1,1% ≈ | −3,7% ✗ | +1,3% ✓ |
| | | 2 | +0,29 dB ✓ | +0,020 ✓ | −3,7% ✓ | −0,4% ≈ | +7,5% ✓ | +0,0% ✓¹ | −3,8% ✗ | +1,1% ≈ |

¹ dz 0,00. Vonis berasal dari pergeseran median yang ditangkap Wilcoxon, bukan efek
berarti.

**Selisih seed 2 − seed 1 sebagai porsi efek FGA seed 1** (|Δ antar-seed| / |Δ seed 1
terhadap baseline|):

| Set | Mode | PSNR | SSIM | LPIPS-VGG | LPIPS-ALEX | FRC tinggi | FRC-64 TOP25 |
|---|---|---:|---:|---:|---:|---:|---:|
| ImageNet-Test | partial | 1% | 0% | 2% | 1% | 27% | 79% |
| | full | 9% | 8% | 1% | 5% | 31% | —² |
| RealSR-V3 | partial | 2% | 2% | 1% | 5% | 9% | 20% |
| | full | 31% | 14% | 4% | —² | 35% | —² |

² Efek seed 1 tidak berbeda nyata dari nol, rasio tidak bermakna.

**Temuan:**

1. **Vonis terhadap baseline stabil.** PSNR, SSIM, LPIPS-VGG, dan FRC pita tinggi ✓
   serta CLIPIQA ✗ pada keempat run di kedua set. Di luar TOP25, vonis hanya berubah pada
   MUSIQ `full` RealSR-V3 (✓ → ≈).
2. **Fidelitas piksel dan LPIPS paling stabil**: selisih antar-seed ≤ 9% dari efek pada
   ImageNet-Test. Pengecualian: PSNR `full` RealSR-V3 (+0,22 → +0,29 dB, 31%).
3. **FRC pita tinggi stabil arahnya, besarnya berupa kisaran** (selisih 9–35% dari efek),
   misalnya `partial` ImageNet-Test +7,0 sampai +9,7%.
4. **FRC-64 TOP25 paling peka seed.** `partial` tetap positif tetapi turun (ImageNet-Test
   +4,2% → +0,9%, dz 0,18 → 0,04; RealSR-V3 +6,1% → +4,9%). `full` sekitar nol di kedua
   seed.
5. **Urutan `partial` vs `full` sebagian besar stabil.** `partial` unggul di FRC tinggi,
   TOP25, LPIPS-ALEX, MUSIQ; `full` unggul di LPIPS-VGG, FRC-AUC, pita rendah dan
   menengah, pada kedua set dan kedua seed. FRC-64 AUC (kedua set), SSIM dan CLIPIQA
   (RealSR-V3) bertukar urutan.
6. **Kurva validasi:** LPIPS validasi `full` seed 2 sudah mendatar (0,2635 di iterasi
   9.500 dan 10.000), jadi dugaan "`full` masih bisa membaik dengan training lebih lama"
   hanya didukung seed 1.

RealSet80 seed 2 tidak dievaluasi (run inferensi gagal sebelum kredit habis; opsional).

---

## Overhead komputasi

Diukur pada NVIDIA L40S, 1 langkah, color fix wavelet, 3 pemanasan dan 20 ulangan
(`out/overhead_v2.1m40/overhead.md`).

| Mode | Param FGA | GFLOPs decoder | Waktu decoder | ms/citra LR 128 | ms/citra LR 250×350 | VRAM puncak LR 250×350 |
|---|---|---|---|---|---|---|
| baseline | 0 | 2.514,5 | 30,0 ms | 100,7 | 1.147 | 6.800 MiB |
| partial | 595.876 | +5,7% | +66,9% | +23,1% | +26,7% | 19.218 MiB (+183%) |
| full | 2.377.964 | +8,6% | +95,3% | +35,2% | +37,8% | 19.228 MiB (+183%) |

Tambahan GFLOPs kecil, tetapi waktu decoder naik jauh lebih besar daripada
GFLOPs-nya. Dugaan kami, penyebabnya adalah FGA yang berjalan di float32 sementara
decoder bawaan berjalan di fp16, ditambah attention berjendela dan Fourier feature
(sin/cos) pada SubPixelMLP yang kurang efisien di GPU dibanding konvolusi. Dugaan ini belum diprofil per operasi. Pada level pipeline, overhead per citra 23 sampai 38%.
Memori puncak pada LR besar hampir tiga kali lipat, dan menjadi biaya praktis
terbesar FGA.

---

## Round-trip VAE (DIV2K)

Sesuai Subbab 2.3.5 proposal, 100 citra HR DIV2K validation dipotong menjadi 660
ubin 512×512, di-encode oleh encoder VAE SD-Turbo, lalu di-decode oleh decoder
dengan dan tanpa FGA. Pengujian ini memisahkan efek FGA pada decoder dari pipeline
SR. Laporan: `out/roundtrip_DIV2K/roundtrip.md` dan `out/stat_roundtrip_DIV2K.md`
(unit analisis citra, n = 100).

| Kondisi | PSNR | FRC-AUC | FRC tinggi | FRC-64 TOP25 |
|---|---|---|---|---|
| tanpa FGA | **27,78** | **0,6241** | 0,3828 | **0,3637** |
| partial | 26,29 ✗ | 0,6115 ✗ | **0,3830** ≈ | 0,3629 ≈ |
| full | 25,37 ✗ | 0,5758 ✗ | 0,3382 ✗ | 0,3293 ✗ |
| partial nolp | 26,27 ✗ | 0,5987 ✗ | 0,3461 ✗ | 0,3435 ✗ |
| full nolp | 25,36 ✗ | 0,5654 ✗ | 0,3198 ✗ | 0,3145 ✗ |

Semua varian menurunkan PSNR (−1,5 sampai −2,4 dB, win rate 0 sampai 4%), dan
hanya `partial` yang mempertahankan pita tinggi. **FGA tidak memperbaiki decoder VAE
untuk latent bersih.** Temuan ini konsisten dengan cara modul dilatih: FGA hanya
pernah melihat latent keluaran pipeline InvSR dari LR terdegradasi, sehingga yang
dipelajarinya adalah koreksi galat khas latent tersebut, bukan rekonstruksi yang
lebih baik secara umum. Pada latent bersih, koreksi itu menjadi gangguan. Hasil ini
juga menunjukkan bahwa perbaikan di set uji berasal dari interaksi FGA dengan latent
InvSR, bukan dari decoder yang lebih kuat.

---

## Panel kualitatif

`out/figures/panel_ImageNet-Test.png` dan `panel_RealSR-V3.png` menampilkan crop
GT, baseline, `partial`, dan `full`. Citra dipilih otomatis oleh
`scripts/make_panels.py`: empat citra dengan kenaikan FRC tinggi `partial` terbesar
dan satu citra dengan penurunan terbesar. Posisi crop dipilih di area bertekstur
tempat galat frekuensi tinggi paling berubah. Untuk ImageNet-Test, kandidat "kalah"
yang GT-nya hampir datar dilewati (`--lose_min_hp 0.015`), karena FRC pita tinggi
pada citra gelap atau datar didominasi noise.

Pada citra "menang", baseline membangkitkan tekstur yang tidak ada di GT, misalnya
helai bulu yang terlalu kontras, serat kayu yang terlalu tegas, dan butiran permukaan.
`partial` dan `full` meredam tekstur itu sehingga lebih dekat ke GT, dengan PSNR crop
naik 3 sampai 6 dB di ImageNet-Test dan 1 sampai 2 dB di RealSR-V3. Pada citra
"kalah" ImageNet-Test (`00033440`, koral berpori), `partial` menghaluskan pori dan
serat kecil yang memang ada di GT, sehingga FRC tinggi turun 0,137 walaupun PSNR crop
masih naik dari 22,27 ke 23,03 dB. Jadi FGA cenderung menekan detail halus hasil
halusinasi, dan sesekali ikut menekan detail asli.

---

## Kalibrasi resep training

Resep `v2.1m40` dipilih setelah serangkaian run kalibrasi (v2 sampai v7) yang
mencoba variasi bobot loss, cutoff frekuensi, backbone LPIPS, loss ketajaman, dan
GAN. Rangkumannya ada di `out/figures/kalibrasi_runs.md`, dan kurva training
`v2.1m40` di `out/figures/train_v2.1m40.png`. Angka validasi antarrun hanya sebanding
jika set validasinya sama (`cache`, `cache_mix`, atau `cache_mix40k`).

---

## Batasan

**FGA dilatih pada satu rezim sampling.** Laten training berasal dari `num_steps = 1`.
Pada 3 dan 5 langkah checkpoint yang sama dipakai tanpa training ulang, dan perbaikan
frekuensi tinggi tidak bertahan (bagian [Sampling 3 dan 5 langkah](#sampling-3-dan-5-langkah)).
Evaluasi multi-langkah juga belum mencakup RealSet80, panel kualitatif, dan overhead.

**Overhead diukur pada satu GPU dan dua citra.** Angka di bagian
[Overhead](#overhead-komputasi) berasal dari L40S dengan satu citra per ukuran LR.
Penyebab kenaikan memori puncak pada LR besar dan kegagalan `full` di L4 belum
diprofil.

**Kualitas persepsi tanpa referensi turun.** CLIPIQA konsisten memburuk, dan pada
RealSet80 tidak ada metrik yang membaik secara signifikan. Panel kualitatif
menunjukkan bahwa penurunan itu sejalan dengan berkurangnya tekstur halusinasi,
tetapi belum ada studi pengguna yang mengonfirmasi preferensi manusia.

**FGA terikat pada latent InvSR.** Round-trip DIV2K menunjukkan bahwa FGA
menurunkan kualitas decoder untuk latent bersih. Modul ini belum tentu berguna
untuk pipeline lain yang memakai decoder VAE yang sama.

**Selisih baseline RealSR-V3 dengan paper.** Metrik berreferensi baseline kita pada
RealSR-V3 lebih rendah daripada yang dilaporkan paper InvSR (PSNR −1,89 dB), dan
penyebabnya belum ditemukan. Perbandingan FGA terhadap baseline tidak terpengaruh,
tetapi angka absolut RealSR-V3 tidak dapat dibandingkan langsung dengan paper.

**Dua seed training.** Variasi antarrun hanya diukur dengan dua seed (bagian
[Variasi antar-seed](#variasi-antar-seed)): cukup untuk menunjukkan arah yang stabil,
belum cukup untuk menaksir sebaran efek. Seed kedua hanya dievaluasi pada 1 langkah di
ImageNet-Test dan RealSR-V3; RealSet80, multi-langkah, ablasi LPIPS, dan sweep `gain`
memakai seed 123456 saja.

**Korelasi antarmetrik.** PSNR dan SSIM saling berkorelasi, begitu pula FRC-AUC
dengan pita-pitanya, sehingga koreksi ganda di sini bersifat konservatif.

---

## Lampiran: evaluasi held-out model v2.1 (data 10k)

Hasil berikut diperoleh sebelum evaluasi eksternal, dari model `v2.1` yang dilatih
pada 5.000 LSDIR dan 5.000 FFHQ dengan 4 undian degradasi per citra. Evaluasinya
memakai 40 citra held-out (20 scene, 2 undian) dari distribusi yang sama, **tanpa
uji statistik**. Bagian ini disimpan sebagai riwayat; sweep `gain` sudah diulang
pada RealSR-V3 dengan uji statistik (bagian [Sweep `gain`](#sweep-gain-pada-realsr-v3)).

### gain 1,0: perilaku terlatih

Acuannya adalah `baseline_onmix`, yaitu InvSR tanpa FGA pada 40 citra yang sama.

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

`gain` adalah pengali cabang residual FGA saat inferensi, yaitu
`output = base + gain × delta`. Nilai 0 melewati FGA sepenuhnya dan menghasilkan
baseline yang persis sama, sedangkan nilai negatif membalik koreksi menjadi
unsharp mask.

| gain | PSNR | SSIM | LPIPS-VGG | FRC-AUC | FRC tinggi | CLIPIQA |
|---|---|---|---|---|---|---|
| −0,5 (partial) | 25,83 | 0,7331 | 0,3579 | 0,4081 | 0,3403 | **0,6907** |
| −0,5 (full) | 26,07 | 0,7381 | 0,3628 | 0,4207 | 0,3735 | 0,6832 |
| **0 (baseline)** | 26,45 | 0,7575 | 0,3400 | 0,4371 | 0,3829 | 0,6686 |
| 1,0 (partial) | 27,04 | 0,7850 | 0,3216 | **0,4870** | **0,4593** | 0,5598 |
| 1,0 (full) | **27,05** | **0,7859** | **0,3136** | 0,4836 | 0,4473 | 0,5789 |

Seluruh metrik bergerak **monoton** terhadap gain: PSNR, SSIM, LPIPS-VGG, dan FRC
membaik seiring gain naik, sedangkan CLIPIQA turun. Karena `gain` adalah parameter
inferensi, seluruh kurva dihasilkan dari satu checkpoint tanpa training ulang,
sehingga posisi model pada kurva trade-off distorsi-persepsi dapat diatur setelah
training selesai.

### Metrik FRC

Fourier Ring Correlation mengukur korelasi antara hasil SR dan ground truth
**secara terpisah untuk tiap cincin frekuensi**, lalu memberi bobot yang sama pada
tiap cincin:

```
FRC(q) = Re[ Σ F_sr · conj(F_gt) ] / sqrt( Σ|F_sr|² · Σ|F_gt|² )
```

PSNR dan SSIM didominasi komponen frekuensi rendah karena spektrum citra natural
meluruh kira-kira sebanding dengan 1/f, sehingga kesalahan pada detail halus nyaris
tidak memengaruhi keduanya. FRC tidak memiliki bias itu karena setiap cincin diberi
bobot yang sama.

| pita | rentang | ukuran fitur |
|---|---|---|
| rendah | 0–33% Nyquist | > 6 piksel: bentuk besar, gradien |
| menengah | 33–67% | 3–6 piksel: tekstur sedang |
| **tinggi** | 67–100% | 2–3 piksel: **detail terhalus** |
